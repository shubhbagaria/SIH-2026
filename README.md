# SIH-2026

Weak-supervision labelling pipeline for OSHA Severe Injury Reports (SIR), scoped to Oil & Gas operations. It uses [Snorkel](https://snorkel.org) labelling functions to produce:

- **SIF-potential labels:** whether an incident had Serious Injury or Fatality potential.
- **IOGP Life-Saving Rule (LSR) labels:** multi-label, one binary label model per rule, 9 rules in total.

These weak labels are intended as training data for a downstream transformer classifier (e.g. DistilBERT).

## Files

| File | Purpose |
|---|---|
| `labelling.py` | SIF-potential weak labelling (load, clean, O&G relevance, LFs, LabelModel) |
| `iogp.py` | IOGP Life-Saving Rule multi-label weak supervision (one binary LabelModel per rule) |
| `lsr_binary.py` | Turns per-rule probabilities into nine boolean LSR columns, with provenance |
| `merge.py` | Builds the final dataset: original columns + `sif_weak_label` + nine IOGP boolean columns |
| `January2015toNovember2025.csv` | Raw OSHA Severe Injury Reports, Jan 2015 – Nov 2025 |
| `final_dataset.csv` / `.parquet` | Final labelled dataset |
| `out/` | SIF weak labels, LF vote matrix, LF analysis |
| `out_lsr/` | Multi-label LSR outputs and per-rule LF diagnostics |
| `out_lsr_binary/` | Binary LSR outputs and per-rule LF diagnostics |

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / macOS
pip install -r requirements.txt
```

## Run order

```bash
python labelling.py January2015toNovember2025.csv
python lsr_binary.py January2015toNovember2025.csv
python merge.py
```

## Data source

OSHA Severe Injury Reports: https://www.osha.gov/severeinjury
