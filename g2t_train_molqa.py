import os
import sys
import json
import logging
import torch
import torch.nn as nn
import transformers
import wandb
from tqdm import tqdm
from dataclasses import dataclass, field
from typing import Optional, List
from torch.utils.data import Dataset
from transformers import (
    AutoConfig, AutoTokenizer, AutoModelForCausalLM,
    Trainer, TrainingArguments
)
from peft import LoraConfig, get_peft_model, TaskType
from torch_geometric.data import Batch, Data

# 1. Robust Import
from g2t_deepseek.graph_tokenizer_gin import GraphTokenizer
from g2t_deepseek.smiles2graph_regression_opt import smiles2graph

# ✅ Add the wandb project name setting here.
os.environ["WANDB_PROJECT"] = "MolQA-DeepSeek-Graph-Finetune"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ================= Configuration =================
@dataclass
class ModelArguments:
    model_name: str = field(default="DeepSeek-R1-Distill-Qwen-7B")
    stage: str = field(default="finetune")
    pretrained_alignment_path: Optional[str] = field(default=None)
    lora_r: int = field(default=64)
    lora_alpha: int = field(default=128)
    lora_dropout: float = field(default=0.05)

@dataclass
class DataArguments:
    dataset_path: str = field(default="./dataset/Llamole-MolQA/molqa_train.json")
    max_len: int = field(default=1024) # Reduced to 1024 for speed

# ================= Fast Dataset =================
class FastMolQADataset(Dataset):
    def __init__(self, data_path, tokenizer, max_len=1024):
        logger.info(f"📂 Loading data from {data_path}...")
        with open(data_path, 'r') as f:
            self.data = json.load(f)
        
        self.tokenizer = tokenizer
        self.max_len = max_len
        
        # Pre-compute graphs
        logger.info("⚛️ Pre-computing Graph Features...")
        self.processed_graphs = []
        
        dummy_x = torch.zeros(1, 9)
        dummy_edge = torch.zeros(2, 0, dtype=torch.long)
        self.dummy_graph = Data(x=dummy_x, edge_index=dummy_edge)

        for entry in tqdm(self.data):
            inp = entry.get("input", "")
            smiles = ""
            if "<mol_start>" in inp and "<mol_end>" in inp:
                smiles = inp.split("<mol_start>")[1].split("<mol_end>")[0].strip()
            elif inp and "C" in inp:
                smiles = inp.strip()
            
            graph_data = None
            if smiles:
                try:
                    graph_dict = smiles2graph(smiles)
                    if graph_dict:
                        if isinstance(graph_dict, dict):
                            x = graph_dict.get('x', graph_dict.get('node_features'))
                            edge = graph_dict.get('edge_index')
                            if x is not None and edge is not None:
                                graph_data = Data(x=torch.tensor(x), edge_index=torch.tensor(edge).long())
                        else:
                            graph_data = graph_dict
                except:
                    pass
            
            if graph_data is None:
                self.processed_graphs.append(self.dummy_graph)
            else:
                self.processed_graphs.append(graph_data)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        entry = self.data[i]
        instruction = entry.get("instruction", "")
        inp = entry.get("input", "")
        out = entry.get("output", "")
        
        source = f"Instruction: {instruction}\nInput: {inp}\nOutput:"
        target = f" {out}{self.tokenizer.eos_token}"
        full_text = source + target
        
        tokenized = self.tokenizer(
            full_text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        input_ids = tokenized.input_ids[0]
        return {
            "input_ids": input_ids,
            "attention_mask": tokenized.attention_mask[0],
            "labels": input_ids.clone(),
            "graph_data": self.processed_graphs[i]
        }

# ================= Collator =================
@dataclass
class FastGraphCollator:
    tokenizer: transformers.PreTrainedTokenizer
    
    def __call__(self, features):
        input_ids = torch.stack([f["input_ids"] for f in features])
        attention_mask = torch.stack([f["attention_mask"] for f in features])
        labels = torch.stack([f["labels"] for f in features])
        
        graph_list = [f["graph_data"] for f in features]
        graph_batch = Batch.from_data_list(graph_list)
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "graph_batch": graph_batch
        }

# ================= ⚡️ 优化后的 Model Wrapper (最终修复版) =================
class FastGraphLLM(nn.Module):
    def __init__(self, llm, graph_tokenizer):
        super().__init__()
        self.llm = llm
        self.graph_tokenizer = graph_tokenizer
        
    def forward(self, input_ids, attention_mask, labels=None, graph_batch=None, **kwargs):
        # 1. 获取 LLM 的 Embedding，这是我们的“目标精度” (通常是 bf16)
        inputs_embeds = self.llm.get_input_embeddings()(input_ids)
        target_dtype = inputs_embeds.dtype  # 🟢 [关键] 获取目标精度
        
        # 2. 图编码
        # 确保输入图数据符合 Graph Tokenizer 的权重类型
        x = graph_batch.x.to(self.graph_tokenizer.atom_encoder.weight.dtype)
        edge_index = graph_batch.edge_index
        batch_idx = graph_batch.batch
        
        # graph_embeddings 可能是 FP32
        graph_embeddings = self.graph_tokenizer(x, edge_index, batch_idx)
        
        # 3. 🟢 [关键修复] 强制转换图向量精度，使其与 LLM 匹配
        # 防止 FP32 的图向量污染了 BF16 的文本向量
        if graph_embeddings.dtype != target_dtype:
            graph_embeddings = graph_embeddings.to(target_dtype)
            
        # 4. 拼接 (Injection)
        graph_embeddings = graph_embeddings.unsqueeze(1) # [B, 1, H]
        inputs_embeds = torch.cat((graph_embeddings, inputs_embeds), dim=1)
        
        # 5. Attention Mask & Labels 调整
        pad_mask = torch.ones((attention_mask.shape[0], 1), device=attention_mask.device)
        attention_mask = torch.cat((pad_mask, attention_mask), dim=1)
        
        if labels is not None:
            ignore = torch.full((labels.shape[0], 1), -100, device=labels.device, dtype=labels.dtype)
            labels = torch.cat((ignore, labels), dim=1)

        return self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True
        )

    # 透传 checkpointing 方法 (防止之前的 AttributeError)
    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)

    def get_input_embeddings(self):
        return self.llm.get_input_embeddings()

    def save_pretrained(self, save_directory):
        self.llm.save_pretrained(save_directory)

# ================= Main =================
def main():
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Settings
    training_args.gradient_checkpointing = True 
    training_args.remove_unused_columns = False
    training_args.ddp_find_unused_parameters = False
    training_args.report_to = ["wandb"]
    
    # Load
    config = AutoConfig.from_pretrained(model_args.model_name, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    logger.info("🧠 Loading Graph Tokenizer...")
    graph_tokenizer = GraphTokenizer(hidden_dim=config.hidden_size, num_layers=5)
    
    # Use weights_only=False to suppress warning if trusted
    if model_args.pretrained_alignment_path:
        pt_path = os.path.join(model_args.pretrained_alignment_path, "graph_tokenizer.pt")
        if os.path.exists(pt_path):
            state_dict = torch.load(pt_path, map_location="cpu")
            graph_tokenizer.load_state_dict(state_dict)
            logger.info(f"🔥 Loaded weights from {pt_path}")
    
    graph_tokenizer = graph_tokenizer.to("cuda")

    logger.info("📦 Loading LLM...")
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name,
        config=config,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        # Let transformer decide best attention
    )
    
    # LoRA
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM, inference_mode=False,
        r=model_args.lora_r, lora_alpha=model_args.lora_alpha, lora_dropout=model_args.lora_dropout,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    
    # Enable gradients for checkpointing
    model.enable_input_require_grads()
    graph_tokenizer.requires_grad_(True)

    model_wrapper = FastGraphLLM(model, graph_tokenizer)

    dataset = FastMolQADataset(data_args.dataset_path, tokenizer, max_len=data_args.max_len)
    collator = FastGraphCollator(tokenizer)

    trainer = Trainer(
        model=model_wrapper,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
    )

    logger.info("🚀 Starting Training...")
    trainer.train()
    
    save_path = os.path.join(training_args.output_dir, "final_model")
    os.makedirs(save_path, exist_ok=True)
    torch.save(graph_tokenizer.state_dict(), os.path.join(save_path, "graph_tokenizer.pt"))
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)

if __name__ == "__main__":
    main()