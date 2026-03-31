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

# Import GIN
from g2t_deepseek.graph_tokenizer_gin import GraphTokenizer

# ================= 🚀 Configuration Area =================
MODEL_PATH = "DeepSeek-R1-Distill-Qwen-7B"
LORA_PATH = "./g2t_model_qm9_gin/finetune/final_model" # Reload the most original generative model
TRAIN_DATA = "./dataset/downstream/qm9_scaffold/qm9_scaffold_train.json"
TEST_DATA = "./dataset/downstream/qm9_scaffold/qm9_scaffold_test.json"
OUTPUT_DIR = "./g2t_model_qm9_sota_regression" # New directory to prevent overwriting previous ones
DEVICE = "cuda"

# 🔥 Parameter Upgrades
BATCH_SIZE = 32   # More stable gradients
LR = 2e-4         # Increase LR in conjunction with BS=32
EPOCHS = 10       # Give enough time to converge
TASK = "homo"     # Focus on conquering the hardest one: HOMO

# ================= Data Processing =================
def extract_number(text):
    import re
    match = re.search(r"[-+]?(?:\d*\.*\d+)(?:[eE][-+]?\d+)?", text)
    return float(match.group(0)) if match else None

class QM9RegressionDataset(Dataset):
    def __init__(self, data_path, task="homo", graph_tokenizer=None):
        with open(data_path, 'r') as f:
            raw_data = json.load(f)
        
        self.data = []
        labels = []
        print(f"🔄 Processing {task} data from {data_path}...")
        
        for entry in tqdm(raw_data):
            if task in entry["instruction"].lower():
                val = extract_number(entry["output"])
                if val is not None:
                    inp = entry["input"]
                    if "<mol_start>" in inp:
                        smi = inp.split("<mol_start>")[1].split("<mol_end>")[0]
                    else:
                        smi = ""
                    self.data.append({"smiles": smi, "label": val, "text": entry["instruction"]})
                    labels.append(val)
        
        # Normalization (Crucial!)
        self.scaler = StandardScaler()
        labels = np.array(labels).reshape(-1, 1)
        self.scaler.fit(labels)
        self.normalized_labels = self.scaler.transform(labels).ravel()
        print(f"   Mean: {self.scaler.mean_[0]:.4f}, Std: {self.scaler.scale_[0]:.4f}")
        
    def __len__(self):
        return len(self.data)
    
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

# ================= Model Definition (BF16 bug fixed) =================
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
        # Force conversion to BF16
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
        return pred.float() # Convert output to float32 to calculate Loss

# ================= Main Training Loop =================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. Load Model
    print("🔄 Loading Pre-trained Models...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16, device_map="auto")
    model_peft = PeftModel.from_pretrained(base_model, LORA_PATH)
    model_peft.train() 
    
    gin_path = os.path.join(LORA_PATH, "graph_tokenizer.pt")
    graph_tokenizer = GraphTokenizer(hidden_dim=config.hidden_size, num_layers=5)
    graph_tokenizer.load_state_dict(torch.load(gin_path, map_location="cpu"))
    graph_tokenizer.to(DEVICE).float().train()

    model = DeepSeekRegressor(model_peft, graph_tokenizer, config.hidden_size).to(DEVICE)
    
    
    # 2. Prepare Data
    train_dataset = QM9RegressionDataset(TRAIN_DATA, task=TASK)
    test_dataset = QM9RegressionDataset(TEST_DATA, task=TASK)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    # 3. Optimizer & Scheduler
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1, verbose=True)
    criterion = nn.MSELoss()
    
    print(f"🚀 Starting V2 Optimization (BS={BATCH_SIZE}, LR={LR})...")
    
    best_mae = float('inf')
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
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
            
        # Evaluation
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
        print(f"\n🏆 Epoch {epoch+1} MAE: {epoch_mae:.5f} (Target < 0.005)")
        
        scheduler.step(epoch_mae)
        
        if epoch_mae < best_mae:
            best_mae = epoch_mae
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pt"))
            print("💾 New Best Model Saved!")

if __name__ == "__main__":
    main()