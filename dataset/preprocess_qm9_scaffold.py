import os
import json
import deepchem as dc
import pandas as pd
import numpy as np
from tqdm import tqdm

# ================= ⚙️ Configuration =================
SOURCE_CSV = "qm9.csv"  # Your original file
OUTPUT_DIR = "./qm9_scaffold_raw"

# 任务定义
TASKS_INSTRUCTION = {
    "homo": "Calculate the HOMO (Highest Occupied Molecular Orbital) energy of this molecule.",
    "lumo": "Calculate the LUMO (Lowest Unoccupied Molecular Orbital) energy of this molecule.",
    "gap": "Calculate the HOMO-LUMO gap of this molecule."
}

def main():
    print(f"🚀 Loading raw data from {SOURCE_CSV}...")
    
    # 1. Load your CSV using DeepChem (without any normalization)

    # This step is only to utilize its Scaffold Splitter algorithm
    loader = dc.data.CSVLoader(
        tasks=['homo', 'lumo', 'gap'], 
        feature_field="smiles", 
        featurizer=dc.feat.DummyFeaturizer()
    )
    dataset = loader.create_dataset(SOURCE_CSV)
    
    print(f"   Loaded {len(dataset)} molecules.")

    # 2. Scaffold Split (8:1:1)
    print("✂️ Performing Scaffold Split (8:1:1)...")
    splitter = dc.splits.ScaffoldSplitter()
    train_dataset, valid_dataset, test_dataset = splitter.train_valid_test_split(
        dataset, frac_train=0.8, frac_valid=0.1, frac_test=0.1, seed=42
    )

    # 3. Save
    def save_split_json(dc_dataset, split_name):
        X = dc_dataset.ids  # SMILES
        y = dc_dataset.y    # [homo, lumo, gap]
        
        data_list = []
        print(f"📦 Processing {split_name} split ({len(X)} samples)...")
        
        # Debugging: Check GAP Mean
        gap_vals = y[:, 2] # Index 2 is gap (based on tasks=['homo', 'lumo', 'gap'] above).
        print(f"   [Check] {split_name} GAP Mean: {np.mean(gap_vals):.4f} (Target: ~0.25)")

        for i, smiles in enumerate(tqdm(X)):
            # Here, the order of y strictly corresponds to the loader tasks=['homo', 'lumo', 'gap']
            # y[i][0] -> homo
            # y[i][1] -> lumo
            # y[i][2] -> gap
            
            # HOMO
            data_list.append({
                "instruction": TASKS_INSTRUCTION["homo"],
                "input": f"<mol_start>{smiles}<mol_end>",
                "output": str(y[i][0])
            })
            
            # LUMO
            data_list.append({
                "instruction": TASKS_INSTRUCTION["lumo"],
                "input": f"<mol_start>{smiles}<mol_end>",
                "output": str(y[i][1])
            })
            
            # Save GAP (force filtering of 0 values)
            gap_val = y[i][2]
            if abs(gap_val) > 1e-6:
                data_list.append({
                    "instruction": TASKS_INSTRUCTION["gap"],
                    "input": f"<mol_start>{smiles}<mol_end>",
                    "output": str(gap_val)
                })

        file_path = os.path.join(OUTPUT_DIR, f"qm9_scaffold_{split_name}.json")
        with open(file_path, 'w') as f:
            json.dump(data_list, f, indent=2)
        print(f"✅ Saved to {file_path}")

    # 4. Create output directory and save all splits
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_split_json(train_dataset, "train")
    save_split_json(valid_dataset, "valid")
    save_split_json(test_dataset, "test")

    print("\n🎉 Data Generation Complete! You are ready to train GAP.")

if __name__ == "__main__":
    main()