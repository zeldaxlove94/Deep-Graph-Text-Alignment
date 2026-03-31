import os
import json
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from peft import PeftModel
from sklearn.preprocessing import StandardScaler
import torch.optim as optim
from g2t_deepseek.graph_tokenizer_gin import GraphTokenizer

# ================= 🧊 LUMO Cooling Configuration =================
MODEL_PATH = "DeepSeek-R1-Distill-Qwen-7B"
LORA_PATH = "./g2t_model_qm9_gin/finetune/final_model"

# 🚨 Critical: Use RAW dataset
TRAIN_DATA = "./dataset/downstream/qm9_scaffold/qm9_scaffold_train.json"
TEST_DATA = "./dataset/downstream/qm9_scaffold/qm9_scaffold_test.json"

# 🚨 Critical: Load the best LUMO model from before
PREV_OUTPUT_DIR = "./g2t_model_qm9_sota_regression_all" 
OUTPUT_DIR = "./g2t_model_qm9_lumo_cool"
DEVICE = "cuda"

BATCH_SIZE = 32
LR = 2e-5          # Cooling starting LR
EPOCHS = 20        
TASK = "lumo"      # 🎯 Target task

# ================= Data Processing (Raw) =================
def extract_number(text):
    import re
    match = re.search(r"[-+]?(?:\d*\.*\d+)(?:[eE][-+]?\d+)?", text)
    return float(match.group(0)) if match else None

class QM9RegressionDataset(Dataset):
    def __init__(self, data_path, task="lumo", graph_tokenizer=None):
        with open(data_path, 'r') as f:
            raw_data = json.load(f)
        
        self.data = []
        labels = []
        print(f"🔄 Loading {task} from {data_path}...")
        
        for entry in tqdm(raw_data):
            inst = entry["instruction"].lower()
            # Strict match lumo (and does not contain gap)
            if task == "lumo" and "lumo" in inst and "gap" not in inst:
                val = extract_number(entry["output"])
                if val is not None:
                    inp = entry["input"]
                    if "<mol_start>" in inp:
                        smi = inp.split("<mol_start>")[1].split("<mol_end>")[0]
                    else:
                        smi = ""
                    self.data.append({"smiles": smi, "label": val, "text": entry["instruction"]})
                    labels.append(val)
        
        # Statistical check
        print(f"📊 Stats: Mean={np.mean(labels):.4f} (Raw Hartree)")
        
        self.scaler = StandardScaler()
        labels_arr = np.array(labels).reshape(-1, 1)
        self.scaler.fit(labels_arr)
        self.normalized_labels = self.scaler.transform(labels_arr).ravel()
        
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            "smiles": item["smiles"],
            "instruction": item["text"],
            "label": torch.tensor(self.normalized_labels[idx], dtype=torch.float32),
            "raw_label": item["label"]
        }

def collate_fn(batch):
    return {
        "smiles": [x["smiles"] for x in batch],
        "instruction": [x["instruction"] for x in batch],
        "labels": torch.stack([x["label"] for x in batch]),
        "raw_labels": [x["raw_label"] for x in batch]
    }

# ================= Model Definition =================
class DeepSeekRegressor(nn.Module):
    def __init__(self, base_model, graph_tokenizer, hidden_dim):
        super().__init__()
        self.base_model = base_model
        self.graph_tokenizer = graph_tokenizer
        self.regression_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        self.regression_head.to(base_model.dtype)
        
    def forward(self, input_ids, attention_mask, graph_embeds):
        text_embeds = self.base_model.get_input_embeddings()(input_ids)
        inputs_embeds = torch.cat((graph_embeds, text_embeds), dim=1)
        bs = inputs_embeds.shape[0]
        graph_mask = torch.ones((bs, 1), device=inputs_embeds.device)
        full_mask = torch.cat((graph_mask, attention_mask), dim=1)
        outputs = self.base_model(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            output_hidden_states=True
        )
        last_hidden = outputs.hidden_states[-1][:, -1, :] 
        pred = self.regression_head(last_hidden).squeeze(-1)
        return pred.float()

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("🔄 Loading Models...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16, device_map="auto")
    model_peft = PeftModel.from_pretrained(base_model, LORA_PATH)
    
    gin_path = os.path.join(LORA_PATH, "graph_tokenizer.pt")
    graph_tokenizer = GraphTokenizer(hidden_dim=config.hidden_size, num_layers=5)
    graph_tokenizer.load_state_dict(torch.load(gin_path, map_location="cpu")) 
    graph_tokenizer.to(DEVICE).float().train()

    model = DeepSeekRegressor(model_peft, graph_tokenizer, config.hidden_size).to(DEVICE)
    
    # 🚨 Load the previous best model for LUMO (MAE ~0.0078)
    # Please ensure this file exists
    best_ckpt = os.path.join(PREV_OUTPUT_DIR, "best_model_lumo.pt")
    print(f"🧊 Loading Checkpoint: {best_ckpt}")
    if os.path.exists(best_ckpt):
        model.load_state_dict(torch.load(best_ckpt))
        print("✅ Checkpoint loaded!")
    else:
        # If not found, try to find the generic best_model.pt
        best_ckpt = os.path.join(PREV_OUTPUT_DIR, "best_model.pt")
        print(f"⚠️ Specific checkpoint not found, trying: {best_ckpt}")
        if os.path.exists(best_ckpt):
            model.load_state_dict(torch.load(best_ckpt))
            print("✅ Checkpoint loaded (fallback)!")
        else:
            raise FileNotFoundError("❌ No checkpoint found!")

    # Data
    train_dataset = QM9RegressionDataset(TRAIN_DATA, task=TASK)
    test_dataset = QM9RegressionDataset(TEST_DATA, task=TASK)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    criterion = nn.MSELoss()
    
    print(f"🚀 Starting LUMO Cool-down (Target: < 0.005)...")
    
    best_mae = 0.0078 # Current baseline
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"LUMO Cooling {epoch+1}/{EPOCHS}")
        
        for batch in pbar:
            optimizer.zero_grad()
            prompts = [f"User: {inst}\nAssistant: " for inst in batch["instruction"]]
            inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)
            graph_embeds = graph_tokenizer.encode_graph_for_llm(batch["smiles"]).to(base_model.dtype).unsqueeze(1)
            
            preds = model(inputs.input_ids, inputs.attention_mask, graph_embeds)
            loss = criterion(preds, batch["labels"].to(DEVICE))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
        
        scheduler.step()
            
        # Eval
        model.eval()
        abs_errors = []
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Validating"):
                prompts = [f"User: {inst}\nAssistant: " for inst in batch["instruction"]]
                inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)
                graph_embeds = graph_tokenizer.encode_graph_for_llm(batch["smiles"]).to(base_model.dtype).unsqueeze(1)
                
                preds_norm = model(inputs.input_ids, inputs.attention_mask, graph_embeds)
                preds_norm = preds_norm.cpu().numpy().reshape(-1, 1)
                preds_real = train_dataset.scaler.inverse_transform(preds_norm).ravel()
                raw_labels = np.array(batch["raw_labels"])
                abs_errors.extend(np.abs(preds_real - raw_labels))
        
        epoch_mae = np.mean(abs_errors)
        lr = optimizer.param_groups[0]['lr']
        print(f"\n❄️ Epoch {epoch+1} LUMO MAE: {epoch_mae:.5f} (LR={lr:.2e})")
        
        if epoch_mae < best_mae:
            best_mae = epoch_mae
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_lumo_cool.pt"))
            print(f"💎 New Best! {epoch_mae:.5f}")

if __name__ == "__main__":
    main()