# SIH-2026: Weak Labelling of Severe Injury Reports for Oil & Gas Safety

A weak-supervision pipeline that turns **~106,000 OSHA Severe Injury Reports (2015–2025)** into a labelled dataset for oil & gas safety analytics. Each report gets two kinds of labels:

1. **SIF potential:** a probability that the incident had *Serious Injury or Fatality* potential, judged by the **energy involved** rather than by how badly the worker was actually hurt.
2. **IOGP Life-Saving Rules:** nine boolean flags marking which [IOGP Life-Saving Rules](https://www.iogp.org/life-savingrules/) the incident relates to (multi-label: a single report can hit several rules).

The labels come from hand-written **labelling functions** (rules over OSHA's OIICS codes, NAICS industry codes and the free-text narrative) combined with [Snorkel](https://snorkel.org)'s `LabelModel`. No manual annotation was needed to produce them. The output is meant as training data for a downstream text classifier (DistilBERT).

---

## Contents

- [Why weak supervision](#why-weak-supervision)
- [Pipeline](#pipeline)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [How to run](#how-to-run)
- [Method](#method)
- [Results](#results)
- [Output schema](#output-schema)
- [Limitations and next steps](#limitations-and-next-steps)
- [Data source](#data-source)

---

## Why weak supervision

OSHA's records say what happened to the worker (amputation, hospitalisation), but not whether the event *could* have killed someone. Severity-based triage misses high-energy near-misses and over-weights low-energy events that happened to turn out badly. Labelling 100k narratives by hand for SIF potential isn't practical, so this project:

- encodes domain knowledge as ~27 SIF labelling functions and ~43 IOGP labelling functions,
- lets Snorkel's `LabelModel` estimate how accurate each function is and resolve their conflicts,
- outputs **probabilistic labels**, and keeps *"no function fired"* (unknown) separate from *"negative"*.

> **Design rule:** SIF labelling functions use only the **Event** (mechanism of energy transfer) and **Source** (object involved) codes, plus the narrative. They never use **Nature** or **Part of Body**, because those describe the *outcome*, and using them would rebuild the severity-based triage this project is meant to replace.

---

## Pipeline

```mermaid
flowchart LR
    A[January2015toNovember2025.csv<br/>raw OSHA SIR] --> B[labelling.py<br/>SIF weak labels]
    A --> C[iogp.py<br/>IOGP LSR probabilities]
    A --> D[lsr_binary.py<br/>9 boolean LSR columns]
    C -. labelling functions .-> D
    B --> E[out/all_weak.parquet]
    C --> F[out_lsr/lsr_labels.parquet]
    D --> G[out_lsr_binary/lsr_binary_all.parquet]
    E --> H[merge.py]
    G --> H
    A --> H
    H --> I[final_dataset.csv / .parquet]
```

---

## Repository layout

| Path | Description |
|---|---|
| `labelling.py` | SIF-potential labelling: loading and cleaning, O&G domain tiering, 27 labelling functions, `LabelModel` fit, export |
| `iogp.py` | IOGP Life-Saving Rule labelling functions (`LFS_BY_RULE`) and one binary `LabelModel` per rule; writes per-rule probabilities and a primary rule |
| `lsr_binary.py` | Reuses the IOGP labelling functions, applies **per-rule thresholds**, and writes nine boolean `lsr_*` columns with provenance |
| `merge.py` | Joins the SIF score and the nine LSR booleans back onto **every** original row |
| `January2015toNovember2025.csv` | Raw OSHA Severe Injury Reports, Jan 2015 – Nov 2025 (105,996 rows, 28 columns) |
| `final_dataset.csv` / `.parquet` | Final labelled dataset (105,996 rows, 41 columns) |
| `out/` | SIF outputs: `all_weak.parquet`, raw vote matrix `L_all.npy`, `lf_analysis.csv` |
| `out_lsr/` | IOGP probabilistic outputs: `lsr_labels.parquet`, `lsr_support.csv`, `lf_<rule>.csv` diagnostics |
| `out_lsr_binary/` | IOGP boolean outputs: `lsr_binary_all.parquet` / `.csv`, `lsr_support.csv`, `lf_<rule>.csv` diagnostics |
| `requirements.txt` | Pinned Python dependencies |

---

## Setup

Requires **Python 3.11**.

```bash
git clone https://github.com/shubhbagaria/SIH-2026.git
cd SIH-2026

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

pip install -r requirements.txt
```

The core dependencies are `pandas`, `numpy`, `pyarrow`, `snorkel`, `torch` (used by Snorkel's `LabelModel`) and `scikit-learn`.

---

## How to run

Run the scripts from the repository root. The input file name is set inside each script, so they take no arguments.

```bash
python labelling.py     # -> out/              SIF weak labels
python iogp.py          # -> out_lsr/          IOGP probabilities + primary rule (optional)
python lsr_binary.py    # -> out_lsr_binary/   nine boolean IOGP columns (+ joins SIF score)
python merge.py         # -> final_dataset.csv / final_dataset.parquet
```

`merge.py` needs both `out/all_weak.parquet` and `out_lsr_binary/lsr_binary_all.parquet`, so run `labelling.py` and `lsr_binary.py` first. `iogp.py` is only needed for the `out_lsr/` probabilistic view; `lsr_binary.py` imports its labelling functions directly.

All outputs from a full run are already committed, so you can explore the results without re-running anything.

---

## Method

### 1. Loading and cleaning (`labelling.load`)

- Columns are renamed to snake_case, and the whitespace in OIICS titles and narratives is normalised. All logic keys off the **numeric codes**, never the title strings.
- Narratives with fewer than **8 words** are dropped from labelling (105,996 → 105,793 rows). `merge.py` brings them back into the final dataset with blank or `False` labels, so no row silently disappears.

### 2. O&G domain tiering

Each report is assigned a `domain_tier` from its NAICS code:

| Tier | Meaning | Example NAICS | Rows |
|---|---|---|---|
| 1 | Core oil & gas | 211 extraction, 213111/213112 drilling & support, 324 refining, 486 pipelines, 2212 gas distribution | 3,873 |
| 2 | Adjacent heavy industry | 325 chemicals, 2211 power generation, 21 mining, 2373 heavy civil, 4247 petroleum wholesale | 4,976 |
| 3 | Other | everything else | 96,944 |

### 3. SIF-potential labelling functions (`labelling.py`)

There are 27 labelling functions in three families. Each one votes `SIF`, `NOT_SIF` or abstains.

- **Event codes (high energy → SIF):** electrical (51), caught in running equipment (64, 65), vehicle strike (24–26), caught between vehicle and structure (27), fire/explosion (31), and falls to a lower level gated by height band.
- **Source and narrative patterns (SIF):** O&G high-energy equipment, stored pressure, hydrocarbon release, confined space, suspended loads, energised equipment / LOTO, hot work, excavation, well operations, explosion, chemical exposure, thermal burns, machine entanglement, falling objects, and failed or absent controls (including negated ones such as "was not tied off").
- **Low-energy signals (NOT_SIF):** same-level slips and trips, overexertion, held objects, environmental heat, minor extremity-only injuries, and low-energy sources.

A binary `LabelModel` (500 epochs, class balance 0.45/0.55, seed 42) combines the votes into `sif_weak_label` ∈ [0, 1]. Rows where every function abstained get **NaN**, not the model's prior. The script also prints a majority-vote baseline as a sanity check.

### 4. IOGP Life-Saving Rules (`iogp.py`, `lsr_binary.py`)

The nine rules are **Energy Isolation, Bypassing Safety Controls, Working at Height, Line of Fire, Safe Mechanical Lifting, Confined Space, Hot Work, Driving** and **Work Authorisation**.

- The task is **multi-label**, but Snorkel's `LabelModel` is single-task, so the pipeline fits **one binary `LabelModel` per rule** (400 epochs) and puts the nine outputs side by side.
- A key signal comes from the OIICS code alone: OIICS separates *"during maintenance, cleaning"* (6411, 652) from *"during regular operation"* (6412, 653). That is exactly the boundary between Energy Isolation and Bypassing Safety Controls, and it yields roughly 15k rule labels without any NLP.
- Rules with fewer than 3 positive labelling functions don't give the `LabelModel` enough overlap to learn from. These fall back to a deterministic OR: any positive function → 0.90, otherwise 0.05.
- `lsr_binary.py` applies **per-rule thresholds** instead of a flat 0.5, because independently fitted models aren't calibrated against each other. The thresholds are 0.55 for Safe Mechanical Lifting and 0.60 for Confined Space (tightened against over-firing) and 0.50 for the rest.
- **Provenance** is kept next to every boolean: `p_<rule>` (probability) and `cov_<rule>` (whether any function fired). That way a `False` from a low-support rule isn't mistaken for a confident negative.

---

## Results

Numbers are from the committed run.

### SIF potential

| Metric | Value |
|---|---|
| Reports in source file | 105,996 |
| Reports labelled (≥ 8-word narrative) | 105,793 |
| Reports with at least one labelling function firing | 84,362 (79.7%) |
| Covered reports with `sif_weak_label > 0.5` | 50,682 (60.1%) |
| Tier-1 O&G reports with `sif_weak_label > 0.5` | 56.8% |

The labelling functions with the widest coverage are `lf_low_energy_unified` (30.6%), `lf_fall_unified` (17.4%), `lf_txt_minor_extremity_only` (13.0%), `lf_evt_caught_running_equipment` (12.5%) and `lf_src_og_high_energy` (11.0%). Per-function coverage, overlap and conflict rates are in `out/lf_analysis.csv`.

### IOGP Life-Saving Rules

| Rule | Labelling functions | Coverage | Method | Threshold | Reports flagged `True` |
|---|---|---|---|---|---|
| Working at Height | 5 | 32.7% | LabelModel | 0.50 | 23,895 |
| Line of Fire | 9 | 30.2% | LabelModel | 0.50 | 19,858 |
| Bypassing Safety Controls | 5 | 19.1% | LabelModel | 0.50 | 14,324 |
| Energy Isolation | 5 | 18.1% | LabelModel | 0.50 | 11,283 |
| Driving | 5 | 35.5% | LabelModel | 0.50 | 10,689 |
| Safe Mechanical Lifting | 4 | 16.0% | LabelModel | 0.55 | 6,142 |
| Hot Work | 4 | 22.5% | LabelModel | 0.50 | 3,108 |
| Confined Space ⚠ | 5 | 29.4% | OR fallback | 0.60 | 1,027 |
| Work Authorisation ⚠ | 1 | 0.01% | OR fallback | 0.50 | 6 |

⚠ = **low support**. OSHA narratives rarely describe permits or confined-space entry explicitly, so a `False` for these rules means *"no evidence found"*, not *"rule does not apply"*.

**Rules flagged per report:** 0 rules: 34,681 · 1 rule: 54,242 · 2 rules: 15,235 · 3 rules: 1,734 · 4 rules: 102 · 5 rules: 2.

---

## Output schema

`final_dataset.csv` / `.parquet` contains all **28 original OSHA columns** (`ID`, `EventDate`, `Employer`, `Primary NAICS`, `Final Narrative`, `Event`, `Source`, …) plus:

| Column | Type | Meaning |
|---|---|---|
| `sif_weak_label` | float / NaN | P(SIF potential). NaN means no labelling function fired, or the narrative was under 8 words |
| `sif_covered` | bool | At least one SIF labelling function fired |
| `lsr_energy_isolation` … `lsr_work_authorisation` | bool × 9 | IOGP Life-Saving Rule flags |
| `n_rules` | int | Number of LSR flags that are `True` |
| `unmapped` | bool | `True` when no LSR flag is set |

`out_lsr_binary/lsr_binary_all.parquet` additionally holds `domain_tier` and the per-rule provenance columns `p_<rule>` and `cov_<rule>`.

---

## Limitations and next steps

- **No gold set yet.** The labels haven't been checked against hand-annotated data. `labelling.validate_against_gold()` is ready for a 500-row gold set and gates on agreement: ≥ 0.85 proceed, 0.70–0.85 proceed and report noise, < 0.70 fix the labelling functions first. `lsr_binary.py` has `tune_thresholds()` and `evaluate()` stubs to replace the hand-set thresholds once that set exists.
- **Coverage.** About 20% of reports get no SIF vote. These are left unlabelled on purpose rather than guessed.
- **Low-support rules.** Work Authorisation and Confined Space are rarely described in OSHA narratives, so treat them with caution.
- **Downstream model.** The next stage is to fine-tune **DistilBERT** (`distilbert-base-uncased`) on the narratives using `sif_weak_label` and the `lsr_*` columns as targets. That lets the model generalise beyond the keyword rules to reports where no labelling function fired.
- **Leak-free evaluation.** The split should be made at training time, by **date and by employer** (train < 2023, val 2023 – mid-2024, test ≥ mid-2024, with employers disjoint from train). A random split would leak near-duplicate narratives from the same site across folds. A reference `temporal_split()` is in `labelling.py`.

---

## Data source

U.S. Occupational Safety and Health Administration, **Severe Injury Reports**: https://www.osha.gov/severeinjury

Records cover January 2015 – November 2025. Injury classifications use the BLS **OIICS** coding system, and industries use **NAICS** codes.
