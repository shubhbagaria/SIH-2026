"""
IOGP Life-Saving Rule binary classification.

Consumes the per-rule LabelModel probabilities and emits a final table with
NINE BOOLEAN COLUMNS -- one per IOGP rule -- plus provenance so a low-support
rule can never be mistaken for a confident negative.

    lsr_energy_isolation            bool
    lsr_bypassing_safety_controls   bool
    lsr_working_at_height           bool
    lsr_line_of_fire                bool
    lsr_safe_mechanical_lifting     bool
    lsr_confined_space              bool
    lsr_hot_work                    bool
    lsr_driving                     bool
    lsr_work_authorisation          bool

Run AFTER lsr_labeling.py.

    python lsr_binary.py <path/to/January2015toNovember2025.csv>
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from snorkel.labeling import PandasLFApplier, LFAnalysis
from snorkel.labeling.model import LabelModel

from labelling import load
from iogp import LFS_BY_RULE, RULES, POS, RANDOM_SEED


# ==========================================================================
# THRESHOLDS
# ==========================================================================
# A flat 0.5 is wrong here. The nine rules have positive rates spanning
# 0.0%-25%, and the LabelModel is not calibrated across independently fitted
# tasks -- a 0.6 from the Driving model and a 0.6 from the Confined Space
# model do not mean the same thing.
#
# These defaults were set from the observed probability distributions and the
# expected prevalence of each rule in a severe-injury corpus. REPLACE THEM
# with tune_thresholds() output as soon as the gold set exists.
# --------------------------------------------------------------------------

THRESHOLDS = {
    "energy_isolation":          0.50,
    "bypassing_safety_controls": 0.50,
    "working_at_height":         0.50,
    "line_of_fire":              0.50,
    "safe_mechanical_lifting":   0.55,   # tightened: crane/rigging over-fires
    "confined_space":            0.60,   # tightened: vessel words are ambiguous
    "hot_work":                  0.50,
    "driving":                   0.50,
    "work_authorisation":        0.50,
}

# Rules with too little support in OSHA SIR to trust a False as a real
# negative. A False here means "no evidence found", not "rule does not apply".
LOW_SUPPORT_RULES = {"work_authorisation", "confined_space"}

MIN_POS_LFS_FOR_LABELMODEL = 3


# ==========================================================================
# FIT ONE RULE -> PROBABILITY + COVERAGE
# ==========================================================================

def fit_rule_probs(df: pd.DataFrame, rule: str, lfs, outdir: Path):
    """Return (prob, covered, meta) for one IOGP rule.

    prob     float array, NaN where no LF fired
    covered  bool array, True where at least one LF voted
    """
    applier = PandasLFApplier(lfs=lfs)
    L = applier.apply(df, progress_bar=False)

    LFAnalysis(L=L, lfs=lfs).lf_summary().to_csv(outdir / f"lf_{rule}.csv")

    covered = (L != -1).any(axis=1)
    n_pos_lfs = sum(1 for f in lfs if "not_" not in f.name and "veto" not in f.name)

    if n_pos_lfs >= MIN_POS_LFS_FOR_LABELMODEL:
        lm = LabelModel(cardinality=2, verbose=False)
        lm.fit(L_train=L, n_epochs=400, seed=RANDOM_SEED, progress_bar=False)
        prob = lm.predict_proba(L)[:, 1].astype(float)
        method = "labelmodel"
    else:
        # Not enough overlapping LFs for accuracy estimation -- the LabelModel
        # would silently collapse to majority vote. Use explicit OR instead.
        prob = np.where((L == POS).any(axis=1), 0.90, 0.05).astype(float)
        method = "rule_or_fallback"

    prob[~covered] = np.nan

    meta = dict(
        rule=rule,
        n_lfs=len(lfs),
        n_pos_lfs=n_pos_lfs,
        method=method,
        coverage=round(float(covered.mean()), 4),
        threshold=THRESHOLDS[rule],
        low_support=rule in LOW_SUPPORT_RULES,
    )
    return prob, covered, meta


# ==========================================================================
# BINARISE
# ==========================================================================

def binarise(probs: pd.DataFrame, covered: pd.DataFrame) -> pd.DataFrame:
    """Apply per-rule thresholds. Uncovered rows -> False.

    NaN means no labelling function voted on that rule for that row. That is
    an ABSTENTION, not a negative. It is mapped to False so the column is a
    clean boolean, and the companion *_covered column preserves the fact that
    the False was uninformed.
    """
    out = pd.DataFrame(index=probs.index)
    for rule in RULES:
        thr = THRESHOLDS[rule]
        out[f"lsr_{rule}"] = (probs[rule].fillna(0.0) >= thr).astype(bool)
    return out


# ==========================================================================
# THRESHOLD TUNING (run once the gold set exists)
# ==========================================================================

# def tune_thresholds(probs: pd.DataFrame, gold: pd.DataFrame,
#                     grid=np.arange(0.30, 0.86, 0.05)) -> dict:
#     """Pick the per-rule threshold that maximises F1 against hand labels.

#     gold must contain one boolean column per rule, named exactly as RULES,
#     aligned row-for-row with probs.
#     """
#     from sklearn.metrics import f1_score

#     best = {}
#     for rule in RULES:
#         if rule not in gold.columns:
#             best[rule] = THRESHOLDS[rule]
#             continue
#         y = gold[rule].astype(int).values
#         p = probs[rule].fillna(0.0).values
#         if y.sum() == 0:
#             best[rule] = THRESHOLDS[rule]
#             print(f"  {rule:26s} no positives in gold -- keeping default")
#             continue
#         scores = [(f1_score(y, (p >= t).astype(int), zero_division=0), t)
#                   for t in grid]
#         f1, t = max(scores)
#         best[rule] = round(float(t), 2)
#         print(f"  {rule:26s} thr={t:.2f}  F1={f1:.3f}")
#     return best


# def evaluate(binary: pd.DataFrame, gold: pd.DataFrame):
#     """Per-rule and macro metrics against the gold set."""
#     from sklearn.metrics import f1_score, precision_score, recall_score

#     rows = []
#     for rule in RULES:
#         if rule not in gold.columns:
#             continue
#         y = gold[rule].astype(int).values
#         yh = binary[f"lsr_{rule}"].astype(int).values
#         rows.append(dict(
#             rule=rule,
#             support=int(y.sum()),
#             precision=round(precision_score(y, yh, zero_division=0), 3),
#             recall=round(recall_score(y, yh, zero_division=0), 3),
#             f1=round(f1_score(y, yh, zero_division=0), 3),
#         ))
#     res = pd.DataFrame(rows)
#     print(res.to_string(index=False))
#     print(f"\nmacro-F1 = {res.f1.mean():.3f}")

#     # Hamming loss over the multi-label matrix
#     cols = [r for r in RULES if r in gold.columns]
#     Y = gold[cols].astype(int).values
#     YH = binary[[f"lsr_{r}" for r in cols]].astype(int).values
#     print(f"hamming loss = {(Y != YH).mean():.4f}")
#     return res


# ==========================================================================
# MAIN
# ==========================================================================

def run(csv_path: str, outdir: str = "./out_lsr_binary"):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)

    missing = set(RULES) - set(LFS_BY_RULE)
    extra = set(LFS_BY_RULE) - set(RULES)
    assert not missing and not extra, \
        f"RULES / LFS_BY_RULE mismatch -- missing: {missing}, extra: {extra}"

    df = load(csv_path)          # no temporal_split -- label everything

    prob_cols, cov_cols, support = {}, {}, []

    for rule, lfs in LFS_BY_RULE.items():
        prob, covered, meta = fit_rule_probs(df, rule, lfs, out)
        prob_cols[rule] = prob
        cov_cols[rule] = covered
        support.append(meta)
        print(f"[{rule:26s}] cov={meta['coverage']:.3f}  "
              f"thr={meta['threshold']:.2f}  {meta['method']}")

    probs = pd.DataFrame(prob_cols, index=df.index)
    covered = pd.DataFrame(cov_cols, index=df.index)
    binary = binarise(probs, covered)

    # ---- assemble final table -------------------------------------------
    final = pd.DataFrame({
        "id": df["id"].values,
        "event_date": df["event_date"].values,
        "employer": df["employer"].values,
        "naics": df["naics"].values,
        "domain_tier": df["domain_tier"].values,
        "narrative": df["narrative"].values,
    }, index=df.index)

    # the nine requested boolean features
    for rule in RULES:
        final[f"lsr_{rule}"] = binary[f"lsr_{rule}"].values

    # provenance -- keep separate from the boolean features
    for rule in RULES:
        final[f"p_{rule}"] = probs[rule].values
        final[f"cov_{rule}"] = covered[rule].values

    bool_cols = [f"lsr_{r}" for r in RULES]
    final["n_rules"] = final[bool_cols].sum(axis=1)
    final["unmapped"] = final["n_rules"] == 0

    # ---- join the SIF score ---------------------------------------------
    sif_path = Path("./out/all_weak.parquet")
    if sif_path.exists():
        # The source CSV contains a handful of duplicate IDs (3 in this
        # release). Without deduplication the merge fans out and inflates the
        # row count, which silently corrupts every downstream count.
        sif = (pd.read_parquet(sif_path)[["id", "sif_weak_label", "sif_covered"]]
               .drop_duplicates(subset="id", keep="first"))
        before = len(final)
        final = final.merge(sif, on="id", how="left")
        assert len(final) == before, f"merge fan-out: {before} -> {len(final)}"
        print(f"\n[join] merged sif_weak_label for "
              f"{final.sif_weak_label.notna().sum():,} rows")
    else:
        print(f"\n[warn] {sif_path} not found -- run labelling.py first")

    final.to_parquet(out / "lsr_binary_all.parquet", index=False)
    final[["id", "narrative"] + bool_cols].to_csv(
        out / "lsr_binary_all.csv", index=False)
    pd.DataFrame(support).to_csv(out / "lsr_support.csv", index=False)

    # ---- report ----------------------------------------------------------
    print("\n=== TRUE counts per rule ===")
    for c, v in final[bool_cols].sum().sort_values(ascending=False).items():
        flag = "  <-- LOW SUPPORT" if c.replace("lsr_", "") in LOW_SUPPORT_RULES else ""
        print(f"  {c:36s} {v:7,d}  ({v/len(final)*100:5.2f}%){flag}")

    print("\n=== rules per row ===")
    print(final["n_rules"].value_counts().sort_index().to_string())

    print("\n=== tier-1 O&G TRUE counts ===")
    t1 = final[final.domain_tier == 1]
    print(f"  (n = {len(t1):,})")
    for c, v in t1[bool_cols].sum().sort_values(ascending=False).items():
        print(f"  {c:36s} {v:6,d}  ({v/len(t1)*100:5.2f}%)")

    print(f"\n[export] {out}/lsr_binary_all.parquet   rows={len(final):,}")
    print(f"[export] {out}/lsr_binary_all.csv       (id + narrative + 9 bools)")

    return final


if __name__ == "__main__":
    import sys
    csv = "January2015toNovember2025.csv"
    run(csv_path=csv)