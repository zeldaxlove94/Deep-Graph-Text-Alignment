import json
import re
import random
from tqdm import tqdm

def extract_content(text, start_tag, end_tag):
    """Extract the content between the tags"""
    pattern = f"{re.escape(start_tag)}(.*?){re.escape(end_tag)}"
    match = re.search(pattern, text, re.DOTALL)
    return match.group(1).strip() if match else None

def process_molqa_data(input_file, output_file):
    with open(input_file, 'r') as f:
        raw_data = json.load(f)

    augmented_data = []
    
    print(f"🔄 Processing {len(raw_data)} raw samples...")

    for entry in tqdm(raw_data):
        original_instruction = entry['instruction']
        original_output = entry['output']
        properties = entry.get('property', {})
        
        # 1. Extract key information
        smiles = extract_content(original_output, "<mol_start>", "<mol_end>")
        
        # If SMILES cannot be extracted, this data might be problematic, skip or keep original
        if not smiles:
            continue

        # === Task A: Forward Design ===
        # Keep the original logic to train the LLM's instruction-following capability
        # Graph Tokenizer input is empty here, relying solely on LLM
        task_a = {
            "instruction": original_instruction,
            "input": "", # Graph Tokenizer sees empty here, which is expected
            "output": original_output,
            "source": "molqa_forward"
        }
        augmented_data.append(task_a)

        # === Task B: Molecule Captioning & Regression ===
        # 🔥 Core: Put SMILES into Input to activate Graph Tokenizer
        # We turn the constraints in Instruction into Output, letting the model describe the graph
        
        # Construct a descriptive Output
        prop_desc = []
        if 'SC' in properties: prop_desc.append(f"Synthetic Complexity score: {properties['SC']}")
        if 'SA' in properties: prop_desc.append(f"Synthetic Accessibility score: {properties['SA']}")
        if 'BBBP' in properties: prop_desc.append(f"Blood-Brain Barrier Penetration: {'Yes' if properties['BBBP'] == 1 else 'No'}")
        if 'HIV' in properties: prop_desc.append(f"HIV Inhibition: {'Active' if properties['HIV'] == 1 else 'Inactive'}")
        
        # Extract text features from the original Instruction as a "Caption"
        # For example, change "Can you design a molecule with MW 243..." to "This molecule has a MW of 243..."
        # Handled simply here, allowing the model to learn to predict properties from the graph
        
        task_b_instruction = "Analyze the structure of the molecule and predict its properties and synthetic accessibility."
        task_b_input = f"<mol_start>{smiles}<mol_end>"
        
        # Construct Output: Combine the analysis part of the original text with property values
        # Extract the analysis text before <design_start>
        analysis_text = original_output.split("<design_start>")[0].strip()
        if analysis_text.startswith("To satisfy the requirements:"):
            analysis_text = analysis_text.replace("To satisfy the requirements:", "Analysis:")
            
        task_b_output = f"{analysis_text}\nKey Properties:\n" + "\n".join(prop_desc)
        
        task_b = {
            "instruction": task_b_instruction,
            "input": task_b_input, # 🟢 Key point! SMILES is here, Graph Tokenizer will take effect
            "output": task_b_output,
            "source": "molqa_inverse_property"
        }
        augmented_data.append(task_b)

        # === Task C: Synthesis Prediction ===
        # 🔥 Core: Look at the graph (Input), write the synthesis steps (Output)
        synthesis_text = original_output.split("This is step 1 in the retrosynthesis process.")[-1].strip()
        if synthesis_text:
            task_c = {
                "instruction": "Provide the synthesis procedure and reaction template for this molecule.",
                "input": f"<mol_start>{smiles}<mol_end>", # 🟢 Key point! Graph Tokenizer takes effect
                "output": synthesis_text,
                "source": "molqa_synthesis"
            }
            augmented_data.append(task_c)

    # Shuffle the data
    random.shuffle(augmented_data)
    
    print(f"✅ Generated {len(augmented_data)} augmented samples.")
    print(f"💾 Saving to {output_file}...")
    
    with open(output_file, 'w') as f:
        json.dump(augmented_data, f, indent=4)

if __name__ == "__main__":
    # Replace with your actual file paths
    INPUT_FILE = "./dataset/Llamole-MolQA/molqa_train.json"
    OUTPUT_FILE = "./dataset/Llamole-MolQA/converted/molqa_train_augmented.json"
    
    try:
        process_molqa_data(INPUT_FILE, OUTPUT_FILE)
    except FileNotFoundError:
        print("❌ Input file not found, please modify the INPUT_FILE path")