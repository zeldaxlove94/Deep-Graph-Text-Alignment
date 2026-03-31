import os
import json
import torch
import torch.nn as nn
import numpy as np
import pandas as pd # Using pandas to save logs is more convenient
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from peft import PeftModel
from sklearn.metrics import roc_auc_score
import torch.optim as optim
import logging

# Import GIN
from g2t_deepseek.graph_tokenizer_gin import GraphTokenizer

# ================= ⚙️ SOTA Configuration Area (Aligned with Graph2Token paper) =================
DATASET_NAME = "tox21" 

# 📉 SOTA Parameter Settings (Table 4)
BATCH_SIZE = 16    # Small Batch
LR = 1e-5          # Low LR
EPOCHS = 20        # Multiple Epochs

# Automatically configure parameters
if DATASET_NAME == "tox21":
    NUM_TASKS = 12
else:
    NUM_TASKS = 1

MODEL_PATH = "DeepSeek-R1-Distill-Qwen-7B"
LORA_PATH = "./g2t_model_qm9_gin/finetune/final_model"
DATA_ROOT = f"./dataset/downstream/{DATASET_NAME}_scaffold"
TRAIN_FILE = os.path.join(DATA_ROOT, f"{DATASET_NAME}_scaffold_train.json")
TEST_FILE = os.path.join(DATA_ROOT, f"{DATASET_NAME}_scaffold_test.json")
OUTPUT_DIR = f"./g2t_model_cls_{DATASET_NAME}_sota" # New directory
DEVICE = "cuda"

# ================= 📦 Data Processing (Unchanged) =================
class MoleculeDataset(Dataset):
    def __init__(self, data_path, dataset_name, graph_tokenizer=None):
        with open(data_path, 'r') as f:
            raw_data = json.load(f)
        self.data = []
        self.dataset_name = dataset_name
        print(f"🔄 Loading {dataset_name} from {data_path}...")
        for entry in tqdm(raw_data):
            label_str = entry["output"]
            if dataset_name == "tox21":
                try:
                    if isinstance(label_str, str):
                        import ast
                        label = ast.literal_eval(label_str)
                    else:
                        label = label_str
                    label = [l if l is not None and l != -1 else float('nan') for l in label]
                except:
                    continue
            else:
                if "Active" in label_str or "Yes" in label_str or "1" == label_str.strip():
                    label = [1.0]
                else:
                    label = [0.0]
            inp = entry["input"]
            if "<mol_start>" in inp:
                smi = inp.split("<mol_start>")[1].split("<mol_end>")[0]
            else:
                smi = ""
            self.data.append({
                "smiles": smi, 
                "instruction": entry["instruction"],
                "label": torch.tensor(label, dtype=torch.float32)
            })
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]

def collate_fn(batch):
    return {
        "smiles": [x["smiles"] for x in batch],
        "input_ids": [x["instruction"] for x in batch],
        "labels": torch.stack([x["label"] for x in batch])
    }

# ================= 🧠 Model Definition (Unchanged) =================
class DeepSeekClassifier(nn.Module):
    def __init__(self, base_model, graph_tokenizer, hidden_dim, num_tasks):
        super().__init__()
        self.base_model = base_model
        self.graph_tokenizer = graph_tokenizer
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_tasks)
        )
        self.classifier.to(base_model.dtype)
        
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
        logits = self.classifier(last_hidden)
        return logits.float()

# ================= 🔥 Main Training Loop (Upgraded Version) =================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 📝 Initialize Log file
    log_file_path = os.path.join(OUTPUT_DIR, "training_log.csv")
    print(f"📝 Logging results to: {log_file_path}")
    
    # If the file does not exist, write the header
    if not os.path.exists(log_file_path):
        with open(log_file_path, "w") as f:
            f.write("Epoch,Train_Loss,Test_AUC,Best_AUC\n")

    # 1. Model Loading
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

    model = DeepSeekClassifier(model_peft, graph_tokenizer, config.hidden_size, NUM_TASKS).to(DEVICE)
    
    # 2. Data Loading
    train_dataset = MoleculeDataset(TRAIN_FILE, DATASET_NAME)
    test_dataset = MoleculeDataset(TEST_FILE, DATASET_NAME)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss() 
    
    print(f"🚀 Starting SOTA Run on {DATASET_NAME.upper()} (LR={LR}, BS={BATCH_SIZE})...")
    
    best_auc = 0.0
    best_epoch = 0
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for batch in pbar:
            optimizer.zero_grad()
            prompts = [f"User: {inst}\nAssistant: " for inst in batch["input_ids"]]
            inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)
            graph_embeds = graph_tokenizer.encode_graph_for_llm(batch["smiles"]).to(base_model.dtype).unsqueeze(1)
            
            logits = model(inputs.input_ids, inputs.attention_mask, graph_embeds)
            
            labels = batch["labels"].to(DEVICE)
            if DATASET_NAME == "tox21":
                mask = ~torch.isnan(labels)
                loss = criterion(logits[mask], labels[mask])
            else:
                loss = criterion(logits, labels)
                
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
            
        # Evaluation
        model.eval()
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Validating"):
                prompts = [f"User: {inst}\nAssistant: " for inst in batch["input_ids"]]
                inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)
                graph_embeds = graph_tokenizer.encode_graph_for_llm(batch["smiles"]).to(base_model.dtype).unsqueeze(1)
                
                logits = model(inputs.input_ids, inputs.attention_mask, graph_embeds)
                probs = torch.sigmoid(logits)
                all_labels.append(batch["labels"].cpu().numpy())
                all_probs.append(probs.cpu().numpy())
        
        y_true = np.concatenate(all_labels, axis=0)
        y_pred = np.concatenate(all_probs, axis=0)
        
        auc_scores = []
        for i in range(NUM_TASKS):
            valid_mask = ~np.isnan(y_true[:, i])
            if np.sum(valid_mask) > 0:
                try:
                    score = roc_auc_score(y_true[valid_mask, i], y_pred[valid_mask, i])
                    auc_scores.append(score)
                except:
                    pass
        
        mean_auc = np.mean(auc_scores) * 100
        
        if mean_auc > best_auc:
            best_auc = mean_auc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_cls_model.pt"))
            print(f"🔥 New Best! {mean_auc:.2f}%")
        
        print(f"\n🏆 Epoch {epoch+1} ROC-AUC: {mean_auc:.2f}% (Best: {best_auc:.2f}% at Ep {best_epoch})")
        
        # 📝 Write to Log
        with open(log_file_path, "a") as f:
            avg_train_loss = total_loss / len(train_loader)
            f.write(f"{epoch+1},{avg_train_loss:.5f},{mean_auc:.4f},{best_auc:.4f}\n")

    print("\n" + "="*50)
    print(f"🏁 Training Finished!")
    print(f"🌟 Best ROC-AUC: {best_auc:.2f}% (Epoch {best_epoch})")
    print(f"📂 Log saved to: {log_file_path}")
    print("="*50)

if __name__ == "__main__":
    main()