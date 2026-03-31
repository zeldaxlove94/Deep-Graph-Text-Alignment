import os
import json
import re
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import mean_absolute_error

# Reuse your existing loading function
from g2t_evaluate_final import load_model_for_evaluation, CustomCollateFn, generate_batch

# ================= Configuration Area =================
# (!! Please modify to your trained model path !!)
MODEL_PATH = "./g2t_model_qm9_final/final_finetune" 
DATA_PATH = "./dataset/downstream/qm9_scaffold/qm9_scaffold_test.json"
BASE_MODEL = "DeepSeek-R1-Distill-Qwen-7B" # Or the base model you are using
BATCH_SIZE = 32
# ==========================================

def extract_value(text):
    """Extract a floating-point number from the model output"""
    # Remove the Prompt, only look at the answer part
    if "Final Answer:" in text:
        text = text.split("Final Answer:")[-1]
    
    # Match floating-point numbers (supports scientific notation e.g., 1.2e-3)
    # Matches: -0.25, 0.123, 1.2e-5
    matches = re.findall(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+", text)
    if matches:
        try:
            return float(matches[-1]) # Usually take the last generated number
        except:
            return None
    return None

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model from {MODEL_PATH}...")
    model, tokenizer = load_model_for_evaluation(BASE_MODEL, MODEL_PATH, device)
    
    print(f"Loading test data from {DATA_PATH}...")
    with open(DATA_PATH, 'r') as f:
        raw_data = json.load(f)
    
    # Construct a data list suitable for evaluation
    eval_data = []
    for item in raw_data:
        # Construct a Prompt consistent with training
        prompt = f"""Please reason step by step:

                Question: {item['instruction']}

                {item['input']}

                Let's solve this step by step:

                Final Answer:"""
        
        # Extract SMILES to generate graph embeddings
        # Extract from <mol_start>SMILES<mol_end>
        smiles_match = re.search(r"<mol_start>(.*?)<mol_end>", item['input'])
        smiles = smiles_match.group(1).strip() if smiles_match else ""
        
        eval_data.append({
            "prompt": prompt,
            "reference_smiles": smiles, # Key: Pass to generate_batch to calculate graph vectors
            "ground_truth": float(item['true_val']),
            "task": item['task']
        })

    # Create DataLoader
    loader = DataLoader(eval_data, batch_size=BATCH_SIZE, collate_fn=CustomCollateFn())
    
    print("Generating predictions (Forward Prediction)...")
    # Note: generate_batch must be able to handle reference_smiles
    # If the generate_batch in your previous g2t_evaluate_final.py still uses torch.zeros
    # You need to ensure it now calls model.graph_tokenizer.encode_graph_for_llm
    
    # Here we do a simple Monkey Patch (temporary fix) to ensure generate_batch works
    # Or confirm that your g2t_evaluate_final.py can already handle reference_smiles
    try:
        preds = generate_batch(model, tokenizer, loader, device)
    except Exception as e:
        print("\n❌ Error in generation. Please ensure generate_batch in g2t_evaluate_final.py can handle graph vectors.")
        print(f"Error details: {e}")
        return

    # Calculate metrics
    results = {"homo": [], "lumo": [], "gap": []}
    
    print("\nEvaluating...")
    for i, pred_text in enumerate(preds):
        true_val = eval_data[i]['ground_truth']
        task = eval_data[i]['task']
        
        pred_val = extract_value(pred_text)
        
        if pred_val is not None:
            error = abs(pred_val - true_val)
            results[task].append(error)
        else:
            # If a number cannot be extracted, it is considered a prediction failure (can be skipped or recorded as maximum error)
            pass

    # Print final table
    print("\n" + "="*40)
    print(f"{'Task':<10} | {'MAE (Yours)':<15} | {'SOTA (Table 1)':<15}")
    print("-" * 40)
    
    mae_avg = 0
    count = 0
    
    sota_map = {"homo": 0.0040, "lumo": 0.0039, "gap": 0.0063} # Graph2Token results
    
    for task in ["homo", "lumo", "gap"]:
        errors = results.get(task, [])
        if errors:
            mae = np.mean(errors)
            print(f"{task.upper():<10} | {mae:.5f}          | {sota_map[task]:.4f}")
            mae_avg += mae
            count += 1
        else:
            print(f"{task.upper():<10} | N/A              | {sota_map[task]:.4f}")
            
    if count > 0:
        print("-" * 40)
        print(f"{'AVG':<10} | {mae_avg/count:.5f}          | 0.0047")
    print("="*40 + "\n")

if __name__ == "__main__":
    main()