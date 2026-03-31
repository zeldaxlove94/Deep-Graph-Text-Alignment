# Precision-Guarded Graph-Text Alignment for Universal Chemical Understanding (DGTA)

This repository contains the official implementation of the DGTA framework, which integrates Graph Neural Networks (GIN) with Large Language Models (DeepSeek-R1-Distill-Qwen-7B) for advanced molecular property prediction and chemical reasoning. 

By employing a Graph Tokenizer alongside a powerful LLM, this framework achieves state-of-the-art (SOTA) performance across diverse downstream tasks, including molecular classification (Tox21), property regression (QM9), and Molecular Question Answering (MolQA).

## 📁 Repository Structure

```text
DGTA_GITHUB/
├── dataset/                              # Dataset storage and preprocessing scripts
│   ├── preprocess_molqa_graph.py
│   └── preprocess_qm9_scaffold.py
├── g2t_deepseek/                         # Core model architecture
│   ├── graph_tokenizer_gin.py            # Graph Isomorphism Network (GIN) tokenizer
│   └── smiles2graph_regression_opt.py    # Robust SMILES-to-Graph conversion
├── scripts/                              # Fine-tuning and evaluation scripts
│   ├── eval_ours_final.py
│   ├── eval_qm9.py
│   ├── g2t_evaluate_final.py
│   ├── train_classification.py           # Multi-task classification (e.g., Tox21)
│   ├── train_gap.py                      # Property-specific cool-down tuning (GAP)
│   ├── train_lumo.py                     # Property-specific cool-down tuning (LUMO)
│   └── train_qm9_regression.py           # General QM9 regression
├── g2t_train_molqa.py                    # Main entry for MolQA training
├── g2t_train_qm9.py                      # Main entry for QM9 pre-training/training
├── requirements.txt                      # Environment dependencies
└── README.md