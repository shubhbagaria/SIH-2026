"""
Build the final dataset: every original CSV column + sif_weak_label +
the nine IOGP boolean columns.

Run AFTER labelling.py and lsr_binary.py:

    python labelling.py January2015toNovember2025.csv
    python lsr_binary.py January2015toNovember2025.csv
    python merge_final.py

Writes:
    final_dataset.csv
    final_dataset.parquet
"""

from pathlib import Path
import pandas as pd

SOURCE_CSV = "January2015toNovember2025.csv"
SIF_PATH   = Path("./out/all_weak.parquet")
LSR_PATH   = Path("./out_lsr_binary/lsr_binary_all.parquet")
OUT_STEM   = "final_dataset"

RULES = [
    "energy_isolation", "bypassing_safety_controls", "working_at_height",
    "line_of_fire", "safe_mechanical_lifting", "confined_space",
    "hot_work", "driving", "work_authorisation",
]


def main():
    for p in (SIF_PATH, LSR_PATH):
        if not p.exists():
            raise SystemExit(f"missing {p} -- run the labelling scripts first")

    # ---- original data, untouched ---------------------------------------
    src = pd.read_csv(SOURCE_CSV, dtype=str, low_memory=False)
    src["ID"] = src["ID"].astype(str).str.strip()
    print(f"[source] {len(src):,} rows, {len(src.columns)} columns")

    # ---- SIF score -------------------------------------------------------
    sif = pd.read_parquet(SIF_PATH)[["id", "sif_weak_label", "sif_covered"]]
    sif["id"] = sif["id"].astype(str).str.strip()
    sif = sif.drop_duplicates(subset="id", keep="first")

    # ---- IOGP booleans ---------------------------------------------------
    bool_cols = [f"lsr_{r}" for r in RULES]
    lsr = pd.read_parquet(LSR_PATH)[["id"] + bool_cols + ["n_rules", "unmapped"]]
    lsr["id"] = lsr["id"].astype(str).str.strip()
    lsr = lsr.drop_duplicates(subset="id", keep="first")

    # ---- merge -----------------------------------------------------------
    # Left joins keep every original row. Rows dropped during labelling
    # (narratives under 8 words) come back with NaN / False rather than
    # silently disappearing from the deliverable.
    before = len(src)
    out = src.merge(sif, left_on="ID", right_on="id", how="left")
    out = out.merge(lsr, left_on="ID", right_on="id", how="left",
                    suffixes=("", "_lsr"))
    assert len(out) == before, f"merge fan-out: {before} -> {len(out)}"

    out = out.drop(columns=[c for c in ("id", "id_lsr") if c in out.columns])

    # unlabelled rows -> False, not NaN, so the nine columns stay clean bools
    for c in bool_cols:
        out[c] = out[c].fillna(False).astype(bool)
    out["sif_covered"] = out["sif_covered"].fillna(False).astype(bool)
    out["n_rules"] = out["n_rules"].fillna(0).astype(int)
    out["unmapped"] = out["n_rules"] == 0

    # ---- write -----------------------------------------------------------
    out.to_csv(f"{OUT_STEM}.csv", index=False)
    out.to_parquet(f"{OUT_STEM}.parquet", index=False)

    # ---- report ----------------------------------------------------------
    scored = out.sif_weak_label.notna()
    print(f"\n[final] {len(out):,} rows, {len(out.columns)} columns")
    print(f"  sif_weak_label present : {scored.sum():,} "
          f"({scored.mean()*100:.1f}%)")
    print(f"  sif_weak_label blank   : {(~scored).sum():,} "
          f"(no LF fired -- insufficient evidence)")
    if scored.any():
        print(f"  SIF > 0.5              : "
              f"{(out.sif_weak_label > 0.5).sum():,}")

    print("\n  IOGP TRUE counts:")
    for c in bool_cols:
        v = int(out[c].sum())
        print(f"    {c:34s} {v:7,d}  ({v/len(out)*100:5.2f}%)")
    print(f"    {'unmapped (no rule)':34s} {int(out.unmapped.sum()):7,d}")

    print(f"\n[export] {OUT_STEM}.csv")
    print(f"[export] {OUT_STEM}.parquet")


if __name__ == "__main__":
    main()