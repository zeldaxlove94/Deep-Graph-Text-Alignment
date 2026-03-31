import os
import json
import torch
import re
import argparse
import pandas as pd
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from torch.utils.data import DataLoader, Dataset
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sklearn.metrics import f1_score, mean_absolute_error

# 🟢 Import Graph Tokenizer
try:
    from g2t_deepseek.graph_tokenizer_gin import GraphTokenizer
    from g2t_deepseek.smiles2graph_regression_opt import smiles2graph
    from torch_geometric.data import Batch, Data
except ImportError:
    print("❌ Error: Graph modules not found. Make sure you are in the correct directory.")
    exit()

# Disable RDKit warnings
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

# ================= Tools =================
def extract_smiles(text):
    # Prioritize finding tags
    pattern = r"<mol_start>(.*?)<mol_end>"
    match = re.search(pattern, text)
    if match: return match.group(1).strip()
    
    # Fallback: Regex extraction of the longest string that looks most like SMILES
    candidates = re.findall(r"([CNOPSFIBrclnops\(\)\[\]=+#-]{5,})", text)
    valid_smiles = []
    for cand in candidates:
        if not re.search(r'[CNOcno]', cand): continue
        try:
            if Chem.MolFromSmiles(cand): valid_smiles.append(cand)
        except: continue
    return max(valid_smiles, key=len) if valid_smiles else None

def extract_number(text):
    # Extract the last valid number in the text
    matches = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+(?:[eE][-+]?\d+)?", text)
    if not matches: return None
    try:
        val = float(matches[-1])
        # Filter out obviously unreasonable values (to prevent model hallucination generating infinity)
        if abs(val) > 1e10 or np.isinf(val) or np.isnan(val): return None
        return val
    except: return None

def extract_drug_class(text):
    text = text.lower()
    if "inactive" in text or "does not" in text or "no" in text: return 0
    if "active" in text or "inhibits" in text or "yes" in text: return 1
    return 0

def get_fingerprint(smiles):
    if not smiles: return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048) if mol else None
    except: return None

# ================= Graph Model Wrapper (Fixed Dtype) =================
class GraphLLMInference(torch.nn.Module):
    def __init__(self, llm, graph_tokenizer):
        super().__init__()
        self.llm = llm
        self.graph_tokenizer = graph_tokenizer
        # 🟢 Initialize LayerNorm
        self.projector_norm = torch.nn.LayerNorm(llm.config.hidden_size).to(llm.device).to(llm.dtype)

    def generate(self, input_ids, attention_mask, smiles_list, **kwargs):
        # 1. Graph Encoding (FP32)
        graph_embeds = self.graph_tokenizer.encode_graph_for_llm(smiles_list)
        
        # 2. Text Encoding (BF16)
        text_embeds = self.llm.get_input_embeddings()(input_ids)
        
        # 🟢 [Critical Fix] Convert precision first (FP32 -> BF16), then pass through Norm
        graph_embeds = graph_embeds.to(text_embeds.dtype)
        graph_embeds = self.projector_norm(graph_embeds)
        
        # 3. Concat
        inputs_embeds = torch.cat((graph_embeds.unsqueeze(1), text_embeds), dim=1)
        pad_mask = torch.ones((attention_mask.shape[0], 1), device=attention_mask.device)
        attention_mask = torch.cat((pad_mask, attention_mask), dim=1)
        
        return self.llm.generate(inputs_embeds=inputs_embeds, attention_mask=attention_mask, **kwargs)

# ================= Dataset =================
class MolQADataset(Dataset):
    def __init__(self, data_path):
        with open(data_path, 'r') as f: self.data = json.load(f)
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]

def custom_collate(batch): return batch

# ================= Main =================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--adapter_path", type=str, required=True)
    parser.add_argument("--graph_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_csv", type=str, default="ours_final_result.csv")
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    # 1. Load Components
    print("🚀 Loading LLM...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base_model, args.adapter_path)
    
    print("🧠 Loading Graph Tokenizer...")
    config = base_model.config
    graph_tokenizer = GraphTokenizer(hidden_dim=config.hidden_size, num_layers=5)
    
    # Load weights (ensure FP32)
    state_dict = torch.load(args.graph_path, map_location="cpu")
    graph_tokenizer.load_state_dict(state_dict)
    graph_tokenizer = graph_tokenizer.float().to(base_model.device) 
    
    # Wrapper
    inference_model = GraphLLMInference(model, graph_tokenizer)
    inference_model.eval()

    # 2. Data
    dataset = MolQADataset(args.data_path)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=custom_collate)

    results = {
        "validity": [], "similarity": [], "bleu4": [], 
        "drug_preds": [], "drug_gts": [], 
        "mat_preds": [], "mat_gts": []
    }

    print(f"🧪 Starting Evaluation on {len(dataset)} samples...")
    for batch in tqdm(dataloader):
        prompts = []
        smiles_list = []
        gt_outputs = []
        
        for item in batch:
            instr = item['instruction']
            inp = item.get('input', '')
            
            # Construct Prompt
            prompts.append(f"User: {instr}\n{inp}\nAssistant: ")
            gt_outputs.append(item['output'])
            
            # Extract Graph Input
            s = ""
            if "<mol_start>" in inp and "<mol_end>" in inp:
                s = inp.split("<mol_start>")[1].split("<mol_end>")[0].strip()
            smiles_list.append(s)

        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(base_model.device)
        
        with torch.no_grad():
            outputs = inference_model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                smiles_list=smiles_list,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
            
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        
        responses = []
        for text in decoded:
            if "Assistant:" in text:
                responses.append(text.split("Assistant:")[-1].strip())
            else:
                responses.append(text.strip())

        # 🟢 [Complete Metric Calculation Logic]
        for response, gt, item in zip(responses, gt_outputs, batch):
            # 1. Validity & Similarity
            gen_smi = extract_smiles(response)
            gt_smi = extract_smiles(gt)
            is_valid = 0; sim = 0.0
            if gen_smi:
                fp_gen = get_fingerprint(gen_smi)
                if fp_gen:
                    is_valid = 1
                    if gt_smi:
                        fp_gt = get_fingerprint(gt_smi)
                        if fp_gt: sim = DataStructs.TanimotoSimilarity(fp_gen, fp_gt)
            results["validity"].append(is_valid)
            results["similarity"].append(sim)
            
            # 2. Properties (Drug & Material)
            if "property" in item:
                for k, v in item["property"].items():
                    if k in ["HIV", "BBBP", "BACE"]:
                        # Classification
                        results["drug_preds"].append(extract_drug_class(response))
                        results["drug_gts"].append(int(v))
                    elif k in ["CO2", "N2", "O2", "FFV", "TC"]:
                        # Regression
                        p = extract_number(response)
                        if p is not None: 
                            results["mat_preds"].append(p)
                            results["mat_gts"].append(float(v))
            
            # 3. BLEU-4
            try:
                # Use Smoothing to prevent short sentences from scoring 0
                sf = SmoothingFunction().method1
                bleu = sentence_bleu([gt.split()], response.split(), smoothing_function=sf)
                results["bleu4"].append(bleu)
            except: 
                results["bleu4"].append(0.0)

    # 🟢 [Summary and Printing]
    print("\n" + "="*40)
    val_score = np.mean(results['validity']) * 100
    sim_score = np.mean(results['similarity'])
    bleu_score = np.mean(results['bleu4'])
    
    print(f"Validity       : {val_score:.2f}%")
    print(f"Similarity     : {sim_score:.4f}")
    print(f"BLEU-4         : {bleu_score:.4f}")

    drug_f1 = 0.0
    if results["drug_gts"]:
        drug_f1 = f1_score(results["drug_gts"], results["drug_preds"], average='macro')
        print(f"Drug F1 (Macro): {drug_f1:.4f}")
        
    mat_mae = 0.0
    if results["mat_gts"]:
        mat_mae = mean_absolute_error(results["mat_gts"], results["mat_preds"])
        print(f"Material MAE   : {mat_mae:.4f}")
    
    # Save
    final_res = {
        "Validity": val_score,
        "Similarity": sim_score,
        "BLEU-4": bleu_score,
        "Drug_F1": drug_f1,
        "Material_MAE": mat_mae
    }
    pd.DataFrame([final_res]).to_csv(args.output_csv, index=False)
    print(f"💾 Results saved to {args.output_csv}")

if __name__ == "__main__":
    main()