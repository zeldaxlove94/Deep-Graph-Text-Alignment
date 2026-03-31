import os
import sys
import json
import logging
import torch
import torch.nn as nn
import transformers
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Union
from torch.utils.data import Dataset
from transformers import (
    AutoConfig,  # [New Import] Used to read model config
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)

# ==============================================================================
# IMPORT OPTIMIZED GIN ARCHITECTURE
# ==============================================================================
from g2t_deepseek.graph_tokenizer_gin import GraphTokenizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==============================================================================
# CONFIGURATION CLASS
# ==============================================================================
@dataclass
class ModelArguments:
    model_name: str = field(
        default="DeepSeek-R1-Distill-Qwen-7B",
        metadata={"help": "Path to the base LLM model."}
    )
    stage: str = field(
        default="finetune",
        metadata={"help": "Training stage: 'pretrain' (align only) or 'finetune' (end-to-end)."}
    )
    pretrained_alignment_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the folder containing 'graph_tokenizer.pt' from Stage 1."}
    )
    lora_r: int = field(default=32, metadata={"help": "LoRA rank."})
    lora_alpha: int = field(default=64, metadata={"help": "LoRA alpha."})
    lora_dropout: float = field(default=0.05, metadata={"help": "LoRA dropout."})

@dataclass
class DataArguments:
    dataset_path: str = field(
        default="./dataset/downstream/qm9_scaffold/qm9_scaffold_train.json",
        metadata={"help": "Path to the training data JSON."}
    )
    max_len: int = field(default=512, metadata={"help": "Max sequence length."})

# ==============================================================================
# DATASET & COLLATOR
# ==============================================================================
class QM9Dataset(Dataset):
    def __init__(self, data_path, tokenizer, max_len=512):
        self.data = json.load(open(data_path, 'r'))
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.smiles_list = []
        for entry in self.data:
            input_text = entry.get("input", "")
            if "<mol_start>" in input_text and "<mol_end>" in input_text:
                s = input_text.split("<mol_start>")[1].split("<mol_end>")[0]
                self.smiles_list.append(s)
            else:
                self.smiles_list.append("")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        entry = self.data[i]
        instruction = entry.get("instruction", "")
        inp = entry.get("input", "")
        out = entry.get("output", "")
        
        source_text = f"User: {instruction}\n{inp}\nAssistant: "
        target_text = f"{out}{self.tokenizer.eos_token}"
        full_text = source_text + target_text
        
        tokenized = self.tokenizer(
            full_text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        input_ids = tokenized.input_ids[0]
        attention_mask = tokenized.attention_mask[0]
        labels = input_ids.clone()
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "smiles": self.smiles_list[i]
        }

@dataclass
class GraphDataCollator:
    tokenizer: transformers.PreTrainedTokenizer
    graph_tokenizer: nn.Module

    def __call__(self, features):
        input_ids = torch.stack([f["input_ids"] for f in features])
        attention_mask = torch.stack([f["attention_mask"] for f in features])
        labels = torch.stack([f["labels"] for f in features])
        smiles_batch = [f["smiles"] for f in features]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "smiles_list": smiles_batch
        }

# ==============================================================================
# MODEL WRAPPER
# ==============================================================================
class GraphLLM(nn.Module):
    def __init__(self, llm, graph_tokenizer):
        super().__init__()
        self.llm = llm
        self.graph_tokenizer = graph_tokenizer
        
    def forward(self, input_ids, attention_mask, labels=None, smiles_list=None, **kwargs):
        graph_embeddings = self.graph_tokenizer.encode_graph_for_llm(smiles_list)
        inputs_embeds = self.llm.get_input_embeddings()(input_ids)
        
        # [Fix] Ensure dtype match (BFloat16 / Float32)
        graph_embeddings = graph_embeddings.to(inputs_embeds.dtype)
        graph_embeddings = graph_embeddings.unsqueeze(1)
        
        # Concatenate
        inputs_embeds = torch.cat((graph_embeddings, inputs_embeds), dim=1)
        
        pad_mask = torch.ones((attention_mask.shape[0], 1), device=attention_mask.device)
        attention_mask = torch.cat((pad_mask, attention_mask), dim=1)
        
        if labels is not None:
            ignore_pad = torch.full((labels.shape[0], 1), -100, device=labels.device, dtype=labels.dtype)
            labels = torch.cat((ignore_pad, labels), dim=1)

        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True
        )
        return outputs

# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
def main():
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Force critical training arguments
    training_args.remove_unused_columns = False 
    training_args.report_to = ["tensorboard"]
    training_args.ddp_find_unused_parameters = False
    
    # --------------------------------------------------------------------------
    # 1. Load Tokenizer & Config (Dynamic Dimension Detection)
    # --------------------------------------------------------------------------
    logger.info(f"Loading Config from {model_args.model_name}...")
    # [Critical Fix] Read config first to get the correct hidden_size (e.g., 3584 for Qwen-7B)
    config = AutoConfig.from_pretrained(model_args.model_name, trust_remote_code=True)
    llm_hidden_size = config.hidden_size
    logger.info(f"Detected LLM Hidden Size: {llm_hidden_size}")

    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    # --------------------------------------------------------------------------
    # 2. Initialize Graph Tokenizer (GIN)
    # --------------------------------------------------------------------------
    logger.info(f"Initializing Graph Tokenizer with dim={llm_hidden_size}...")
    # [Critical Fix] Use the detected dimension, do not hardcode 4096!
    graph_tokenizer = GraphTokenizer(hidden_dim=llm_hidden_size, num_layers=5)

    if model_args.pretrained_alignment_path:
        weight_path = os.path.join(model_args.pretrained_alignment_path, "graph_tokenizer.pt")
        if os.path.exists(weight_path):
            logger.info(f"Loading pretrained GIN weights from {weight_path}")
            state_dict = torch.load(weight_path, map_location="cpu")
            
            # [Safety Check] Ensure loaded weights match current config
            if "atom_encoder.weight" in state_dict:
                loaded_dim = state_dict["atom_encoder.weight"].shape[0]
                if loaded_dim != llm_hidden_size:
                    logger.error(f"Shape Mismatch! Pretrained has {loaded_dim}, but current model needs {llm_hidden_size}.")
                    logger.error("You must re-run Stage 1 because the dimensions changed.")
                    sys.exit(1)
                    
            graph_tokenizer.load_state_dict(state_dict)
        else:
            logger.warning(f"Weights not found at {weight_path}! Starting from scratch.")

    graph_tokenizer = graph_tokenizer.to("cuda")

    # --------------------------------------------------------------------------
    # 3. Load LLM Base Model
    # --------------------------------------------------------------------------
    logger.info("Loading LLM...")
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name,
        config=config, # Use the config we loaded
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        #device_map="auto"
    )
    

    # --Definition of stage pretrain (226-229):
    # 🧊 LLM is completely frozen.
    # 🔥 Only train GIN (and Projector).
    # Applicable scenario: When you have millions of unsupervised data samples (like PubChem), and just want GIN to learn to "speak", without needing the LLM to do any heavy lifting.

    # --Definition of stage finetune (230-241):
    # 🔥 Enable LoRA (a portion of LLM parameters are trainable).
    # 🔥 Train GIN.
    # Applicable scenario: When the dataset is small (e.g., MolQA only has tens of thousands of samples) and the task requires reasoning.

    if model_args.stage == "pretrain":
        logger.info("STAGE 1: Pretraining (Freezing LLM, Training GIN)")
        model.requires_grad_(False)
        graph_tokenizer.requires_grad_(True)
        
    elif model_args.stage == "finetune":
        logger.info("STAGE 2: Finetuning (Adding LoRA)")
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=model_args.lora_r,
            lora_alpha=model_args.lora_alpha,
            lora_dropout=model_args.lora_dropout,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()
        graph_tokenizer.requires_grad_(True)

    model_wrapper = GraphLLM(model, graph_tokenizer)

    # --------------------------------------------------------------------------
    # 4. Training
    # --------------------------------------------------------------------------
    dataset = QM9Dataset(data_args.dataset_path, tokenizer, max_len=data_args.max_len)
    collator = GraphDataCollator(tokenizer=tokenizer, graph_tokenizer=graph_tokenizer)

    trainer = Trainer(
        model=model_wrapper,
        args=training_args,
        train_dataset=dataset,
        eval_dataset=dataset,
        data_collator=collator,
    )

    logger.info("Starting training...")
    trainer.train()

    # Save
    save_path = os.path.join(training_args.output_dir, "final_model")
    os.makedirs(save_path, exist_ok=True)
    torch.save(graph_tokenizer.state_dict(), os.path.join(save_path, "graph_tokenizer.pt"))
    if model_args.stage == "finetune":
        model.save_pretrained(save_path)
    logger.info(f"Training complete. Model saved to {save_path}")

if __name__ == "__main__":
    # Print the current device status seen by PyTorch to confirm if only one GPU is visible
    print(f"DEBUG CHECK: Visible Device Count = {torch.cuda.device_count()}")
    print(f"DEBUG CHECK: Current Device Name = {torch.cuda.get_device_name(0)}")
    main()