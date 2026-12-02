# Patient-Similarity Graph Neural Networks for Small Clinical Cohorts

This repository contains the code and results for a chronic kidney disease (CKD) classification benchmark. It compares GCN, GraphSAGE, GATv2, and GIN with a parameter-matched edge-free MLP and seven classical baselines using repeated nested cross-validation.

## Datasets

- **RenalBreath-AI** (100 records)
- **UCI Chronic Kidney Disease** (400 records)
- **ACS Sensors exhaled-breath CKD** (96 records)

## Main findings

With all training labels available, classical models matched or outperformed GNNs. Under severe label scarcity, GCN outperformed gradient boosting by 6.83–17.19 AUROC percentage points across the three datasets. The data audit also found that a three-feature threshold rule reproduced every RenalBreath-AI label.

## Reproduce the benchmark

Run these commands from the repository root:

```bash
python3 -m pip install -r requirements.txt

python3 -m src.phase1_audit
python3 -m src.phase3_graph_experiments
python3 -m src.engine
python3 -m src.phase6_analyses
python3 -m src.uci_ckd_pipeline
python3 -m src.acs_breath_pipeline
```

The [reproduction notebook](notebooks/reproduce_benchmark.ipynb) provides a notebook-based workflow. Evaluation outputs are in [results/](results/), plots are in [figures/](figures/), and the manuscript sources are in [paper/](paper/).
