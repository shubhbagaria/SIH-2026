"""
IOGP Life-Saving Rule (LSR) multi-label weak supervision for OSHA SIR.

Multi-label, not multi-class: one report can be Working at Height AND Line
of Fire simultaneously. Snorkel's LabelModel is single-task, so we fit ONE
BINARY LabelModel PER RULE (9 total) and concatenate the outputs.

Key data insight exploited here: OIICS separates "during maintenance,
cleaning" (6411, 652) from "during regular operation" (6412, 653). That is
precisely the Energy Isolation vs Bypassing Safety Controls boundary, and it
yields ~15k rule labels from a code lookup with no NLP at all.

Outputs:
    lsr_labels.parquet   id + 9 probability columns + argmax primary rule
    lsr_lf_analysis/     per-rule LF diagnostics
    lsr_support.csv      per-rule LF count, coverage, positive rate
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from snorkel.labeling import labeling_function, PandasLFApplier, LFAnalysis
from snorkel.labeling.model import LabelModel

from labelling import load, _s, _txt, _src, _evt

ABSTAIN, NEG, POS = -1, 0, 1
RANDOM_SEED = 42

RULES = [
    "energy_isolation",
    "bypassing_safety_controls",
    "working_at_height",
    "line_of_fire",
    "safe_mechanical_lifting",
    "confined_space",
    "hot_work",
    "driving",
    "work_authorisation",
]


# ==========================================================================
# OIICS CODE SETS
# ==========================================================================

# --- Energy Isolation: work on equipment that should have been isolated ---
EVT_MAINTENANCE_ENTANGLE = ("6411", "652")          # caught/struck DURING MAINTENANCE
EVT_ELECTRICAL           = ("51",)                  # direct electrical exposure

# --- Bypassing Safety Controls: guard/interlock failure in normal running -
EVT_OPERATION_ENTANGLE   = ("6412", "653")          # caught DURING NORMAL OPERATION

# --- Working at Height -----------------------------------------------------
EVT_FALL_LOWER_LEVEL     = ("41", "43")

# --- Line of Fire: struck-by, caught-between, released energy -------------
EVT_STRUCK_BY_FALLING    = ("643",)                 # struck by falling object
EVT_COMPRESSED_SHIFTING  = ("642",)                 # pinched by shifting objects
EVT_STRUCK_AGAINST       = ("63",)
EVT_CAVE_IN              = ("651",)                 # excavation / trench collapse
EVT_COLLAPSE             = ("650", "655", "659")

# --- Driving / mobile plant ------------------------------------------------
EVT_VEHICLE              = ("24", "25", "26", "27")

# --- Hot Work --------------------------------------------------------------
EVT_IGNITION             = ("31",)                  # ignition of vapours/gases


# ==========================================================================
# SOURCE VOCABULARY
# ==========================================================================

# NOTE: "forklift" deliberately EXCLUDED. IOGP Safe Mechanical Lifting covers
# crane/rigging operations; a pedestrian struck by a forklift is Driving +
# Line of Fire. Including it tagged every forklift strike as a lifting event.
SRC_LIFTING = ("crane", "hoist", "sling", "rigging", "derrick",
               "winch", "chain fall", "come along", "spreader bar",
               "telehandler", "overhead lift")

# NOTE: bare "platform" removed -- it matched "forklift, order picker,
# platform truck-powered" (4,594 rows) and mis-tagged forklift strikes as
# working at height. Use qualified phrases only.
SRC_HEIGHT = ("ladder", "scaffold", "roof", "staging",
              "catwalk", "walkway-elevated", "aerial lift", "man lift",
              "machine platform", "personnel platform", "elevated platform",
              "derrick", "tank top", "mezzanine", "structural steel")

SRC_VEHICLE = ("truck", "vehicle", "trailer", "tractor", "forklift",
               "pallet jack", "loader", "excavator", "backhoe", "dozer",
               "skid steer", "atv", "highway vehicle", "pickup")

SRC_HOTWORK = ("welding", "cutting torch", "blow torch", "grinder",
               "plasma", "oxy", "burning")

SRC_ELECTRICAL = ("electric", "wiring", "switchgear", "transformer",
                  "conductor", "power line", "circuit", "panel", "mcc")


# ==========================================================================
# TEXT PATTERNS
# ==========================================================================

RE_LOTO = re.compile(
    r"\b(lock ?out|tag ?out|\bloto\b|de-?energiz\w+|isolat(e|ed|ion)\b|"
    r"zero energy|blind(ed|ing)?\b|blank(ed|ing)?\b|spade[dt]?\b|"
    r"stored energy|residual pressure|bleed(ing)? (down|off)|"
    r"still (energiz\w+|live|running|pressuriz\w+)|"
    r"(was|were) not (locked|tagged|isolated|de-?energiz\w+))", re.I)

RE_GUARD = re.compile(
    r"\b(guard(ing|ed)?\b|interlock|safety (device|switch|gate|light curtain)|"
    r"e-?stop|emergency stop|barrier guard|point of operation|"
    r"(removed|missing|bypass\w*|defeat\w*|disabl\w*|overrid\w*)\b[^.]{0,30}"
    r"(guard|interlock|safety|sensor|switch))", re.I)

# Employer narratives rarely use the word "guard". Machine-contact injuries
# were landing on zero rules -- vegetable slicer, saw kickback, "caught by a
# machine when reaching for wire inside".
RE_MACHINE_CONTACT = re.compile(
    r"\b(contacted|came into contact with|reach(ed|ing) (into|inside|around)|"
    r"hand (entered|slipped into|went into)|"
    r"caught by (a |an |the )?(machine|saw|blade|press|roller)|"
    r"(blade|saw|cutter|press|die|auger|impeller|slicer) (contacted|struck|caught)|"
    r"kick(ed)? ?back)\b", re.I)

RE_HEIGHT = re.compile(
    r"\b(ladder|scaffold|roof(top)?|aerial lift|man ?lift|boom lift|"
    r"scissor lift|elevated (platform|surface|walkway)|"
    r"fall (protection|arrest)|harness|lanyard|anchor point|"
    r"guardrail|tied off|derrick|monkey ?board|tank top|"
    r"fell (from|off) (the )?(roof|ladder|scaffold|platform|truck|tank))", re.I)

RE_HEIGHT_VETO = re.compile(
    r"\b(wet floor|slipped on (the )?(floor|ice|water)|same level|"
    r"from one level to another|between floors)\b", re.I)

RE_LIFTING = re.compile(
    r"\b(crane|hoist(ing|ed)?|rigg(ing|ed)|sling|shackle|spreader bar|"
    r"tag ?line|suspended load|load (shifted|swung|slipped|dropped)|"
    r"lift(ing)? (plan|operation)|overhead (crane|lift)|"
    r"chain fall|come ?along|winch|boom|outrigger)\b", re.I)

RE_LINE_OF_FIRE = re.compile(
    r"\b(struck by|hit by|pinch ?point|caught between|crushed between|"
    r"line of fire|drop(ped)? object|falling (object|pipe|tool|material)|"
    r"swing radius|recoil|whip(lash|ped)?|snapped back|"
    r"released (energy|pressure)|blow ?back|kick ?back|"
    r"under (the )?(load|boom|bucket)|beneath the)", re.I)

RE_EXPLOSION_LOF = re.compile(
    r"\b(explo(de|ded|sion)|ruptur\w+|burst|blew (up|apart)|"
    r"shrapnel|projectile|flying (debris|fragment|piece)|"
    r"released? (pressure|energy)|pressure release)\b", re.I)

# An OBJECT falls onto a PERSON. The earlier "fell onto" branch matched people
# falling onto floors -- "Employee fell onto the floor and fractured the right
# hip" -- which is a same-level trip, the opposite of line of fire.
RE_DROPPED_OBJECT = re.compile(
    r"\b((object|material|tool|pipe|beam|frame|core|debris|load|panel|sheet|"
    r"sheetrock|block|brick|rock|mold|shelf|upright|plate|door|gate|bundle|"
    r"drum|cylinder|coil|log|slab|timber|scaffold) "
    r"(fell|dropped|slid|toppled|tipped)\b"
    r"|\bstruck by (a |an |the )?falling\b"
    r"|\bcrushed by (a |an |the )?falling\b"
    r"|\bfell (from|off) (a |an |the )?(higher|upper|overhead|floor above|level above)\b"
    r"|\bdislodg\w+ (and|the) (fell|struck|hit)\b"
    r"|\bcame loose and (fell|struck)\b"
    r"|\bfell on(to)? (the )?(employee|worker|him|her|his |their )"
    r"|\b(struck|hit) (him|her|the (employee|worker)) (on|in) the (head|back|shoulder|neck)\b"
    r"|\bfrom (a |the )(floor|level|story|storey) above\b)"
    r"|\b(fell|dropped|slid) (off|from) (a |an |the )?(jig|rack|forks|trailer|"
    r"truck|hoist|sling|table|shelf|stack|pallet)\b"
    r"|\b(lost (his|her|their) grip on).{0,30}(fell|dropped)\b"
    r"|\bfell and (hit|struck|pinned|landed on)\b"
    r"|\bpinned (three|two|the|an? )?\w{0,12}(worker|employee)s? (underneath|beneath|under)\b", re.I)
    

RE_CONFINED = re.compile(
    r"\b(confined space|entered (the )?(tank|vessel|silo|sump|pit|manhole|hopper)|"
    r"inside (the )?(tank|vessel|silo|separator|hopper|bin)|"
    r"manhole|tank (cleaning|entry)|vessel entry|"
    r"oxygen (deficien\w+|level)|atmospheric (test|monitor)|"
    r"gas test|standby (man|person|attendant)|rescue plan)", re.I)

# Bare "spark"/"open flame" tagged a burning mulch pile as Hot Work. The rule
# covers a work ACTIVITY under permit, not the presence of heat.
RE_HOTWORK = re.compile(
    r"\b(hot work permit|hot work\b|weld(ing|er|ed)\b|"
    r"cutting torch|oxy-?acetylene|acetylene torch|plasma cut\w*|"
    r"grind(ing|er)\b|brazing|soldering|arc (strike|welding)|"
    r"burn(ing)? bar|slag\b)\b", re.I)

# Bare vehicle nouns matched "truck wash", "automotive shop", "truck damage"
# -- 18.1% of Driving-TRUE rows contained no motion at all. Motion or an
# explicit strike is now required.
RE_DRIVING = re.compile(
    r"\b(driv(ing|er)\b|backing up|reversing|collision|rolled over|"
    r"jack-?knif\w+|lost control of the (truck|vehicle|forklift)|"
    r"struck by (a |an |the )?(truck|vehicle|forklift|loader|trailer|tractor)|"
    r"(vehicle|truck|forklift|loader|trailer) (struck|hit|ran over|"
    r"backed into|rolled onto|pinned)|"
    r"seat ?belt|traffic|roadway|lease road|highway)\b", re.I)

RE_DRIVING_STATIC_VETO = re.compile(
    r"\b(parked|stationary|shut ?down|in the (shop|garage|bay)|"
    r"wash (bay|rack|location)|"
    r"(tripped|slipped|walking|standing|climbing) (on|over|near|in|out of))\b",
    re.I)

RE_PERMIT = re.compile(
    r"\b(permit(-| )?to(-| )?work|\bptw\b|work permit|hot work permit|"
    r"job safety analysis|\bjsa\b|\bjha\b|toolbox talk|"
    r"safe work (method|procedure)|authoris(ed|ation)|authoriz(ed|ation)|"
    r"(no|without|expired|not obtained)[^.]{0,20}permit|"
    r"unauthoriz(ed)?|not (trained|certified|qualified|competent))", re.I)

RE_PINNED_BETWEEN = re.compile(
    r"\b(pinned (between|by|against|under)|caught between|"
    r"crushed between|trapped between|wedged between|"
    r"became pinned|struck against and pinned)\b"
    r"|\b(a |the |one of the )?\w{0,15} (fell|dropped|slid) (off|from) "
    r"(a |an |the )?(jig|rack|forks|trailer|truck|hoist|sling|stack|pallet)\b"
    r"|\bfell and (hit|struck|pinned|landed on)\b", re.I)


# ==========================================================================
# HELPERS
# ==========================================================================

def _has(blob: str, terms) -> bool:
    return any(t in blob for t in terms)


def _mk_evt_lf(name, codes, polarity=POS, exact=False):
    """Factory for OIICS-code labelling functions."""
    def fn(x):
        e = _evt(x)
        hit = (e in codes) if exact else e.startswith(tuple(codes))
        return polarity if hit else ABSTAIN
    fn.__name__ = name
    return labeling_function(name=name)(fn)


def _mk_src_lf(name, terms, polarity=POS):
    def fn(x):
        return polarity if _has(_src(x), terms) else ABSTAIN
    fn.__name__ = name
    return labeling_function(name=name)(fn)


def _mk_txt_lf(name, pattern, polarity=POS):
    def fn(x):
        return polarity if pattern.search(_txt(x)) else ABSTAIN
    fn.__name__ = name
    return labeling_function(name=name)(fn)

@labeling_function(name="dr_src_vehicle_gated")
def dr_src_vehicle_gated(x):
    """Source says vehicle, but only trust it if the narrative agrees.

    OIICS Source often records the employer's equipment context rather than
    what was involved. A dining-room door injury at a trucking firm was being
    tagged Driving.
    """
    if not any(k in _src(x) for k in SRC_VEHICLE):
        return ABSTAIN
    return POS if RE_DRIVING.search(_txt(x)) else ABSTAIN


# ==========================================================================
# PER-RULE LABELLING FUNCTION SETS
# ==========================================================================
# Each rule gets 3-5 LFs: at least one structured (OIICS), one source-based,
# one text-based. Negative LFs are included where a competing rule clearly
# owns the case, which is what gives the LabelModel the overlap it needs.
# --------------------------------------------------------------------------

LFS_BY_RULE = {

    # ---- ENERGY ISOLATION -------------------------------------------------
    "energy_isolation": [
        _mk_evt_lf("ei_evt_maintenance_entangle", EVT_MAINTENANCE_ENTANGLE),
        _mk_evt_lf("ei_evt_electrical", EVT_ELECTRICAL),
        _mk_src_lf("ei_src_electrical", SRC_ELECTRICAL),
        _mk_txt_lf("ei_txt_loto", RE_LOTO),
        # negative: normal-operation entanglement belongs to guarding
        _mk_evt_lf("ei_evt_not_operation", EVT_OPERATION_ENTANGLE, polarity=NEG),
    ],

    # ---- BYPASSING SAFETY CONTROLS ----------------------------------------
    "bypassing_safety_controls": [
        _mk_evt_lf("bsc_evt_operation_entangle", EVT_OPERATION_ENTANGLE),
        _mk_txt_lf("bsc_txt_guard", RE_GUARD),
        _mk_txt_lf("bsc_txt_machine_contact", RE_MACHINE_CONTACT),
        _mk_evt_lf("bsc_evt_struck_against_machine", ("6311",)),
        _mk_evt_lf("bsc_evt_not_maintenance", EVT_MAINTENANCE_ENTANGLE, polarity=NEG),
    ],

    # ---- WORKING AT HEIGHT ------------------------------------------------
    "working_at_height": [
        _mk_evt_lf("wah_evt_fall_lower", EVT_FALL_LOWER_LEVEL),
        _mk_src_lf("wah_src_height", SRC_HEIGHT),
        _mk_txt_lf("wah_txt_height", RE_HEIGHT),
        _mk_txt_lf("wah_txt_veto", RE_HEIGHT_VETO, polarity=NEG),
        # negative: same-level falls are not a height rule
        _mk_evt_lf("wah_evt_not_same_level", ("42",), polarity=NEG),
    ],

    # ---- LINE OF FIRE -----------------------------------------------------
    "line_of_fire": [
        _mk_evt_lf("lof_evt_struck_falling", EVT_STRUCK_BY_FALLING),
        _mk_evt_lf("lof_evt_compressed", EVT_COMPRESSED_SHIFTING),
        _mk_evt_lf("lof_evt_cave_in", EVT_CAVE_IN),
        _mk_evt_lf("lof_evt_collapse", EVT_COLLAPSE),
        _mk_txt_lf("lof_txt_line_of_fire", RE_LINE_OF_FIRE),
        _mk_txt_lf("lof_txt_dropped_object", RE_DROPPED_OBJECT), 
        _mk_evt_lf("lof_evt_not_same_level", ("42",), polarity=NEG),
        _mk_txt_lf("lof_txt_explosion", RE_EXPLOSION_LOF),
        _mk_txt_lf("lof_txt_pinned_between", RE_PINNED_BETWEEN),
    ],

    # ---- SAFE MECHANICAL LIFTING ------------------------------------------
    "safe_mechanical_lifting": [
        _mk_src_lf("sml_src_lifting", SRC_LIFTING),
        _mk_txt_lf("sml_txt_lifting", RE_LIFTING),
        _mk_evt_lf("sml_evt_struck_falling", EVT_STRUCK_BY_FALLING),
        _mk_evt_lf("sml_evt_not_same_level", ("42",), polarity=NEG),
    ],

    # ---- CONFINED SPACE ---------------------------------------------------
    "confined_space": [
        _mk_txt_lf("cs_txt_confined", RE_CONFINED),
        # OIICS source titles distinguish "tanks, bins, vats-nonconfined
        # space" from confined-space sources. A bare "tank" match also hits
        # "tanker truck" (1,064 rows), so require explicit confined-space
        # wording and veto the nonconfined variant.
        _mk_src_lf("cs_src_confined", ("confined space", "silo", "manhole",
                                       "sewer", "underground vault")),
        _mk_src_lf("cs_src_nonconfined_veto", ("nonconfined", "non-confined",
                                               "tanker"), polarity=NEG),
        _mk_evt_lf("cs_evt_not_fall", EVT_FALL_LOWER_LEVEL, polarity=NEG),
        _mk_evt_lf("cs_evt_not_vehicle", EVT_VEHICLE, polarity=NEG),
    ],

    # ---- HOT WORK ---------------------------------------------------------
    "hot_work": [
        _mk_evt_lf("hw_evt_ignition", EVT_IGNITION),
        _mk_src_lf("hw_src_hotwork", SRC_HOTWORK),
        _mk_txt_lf("hw_txt_hotwork", RE_HOTWORK),
        _mk_evt_lf("hw_evt_not_fall", EVT_FALL_LOWER_LEVEL, polarity=NEG),
    ],

    # ---- DRIVING ----------------------------------------------------------
    "driving": [
        _mk_evt_lf("dr_evt_vehicle", EVT_VEHICLE),
        dr_src_vehicle_gated,                   
        _mk_txt_lf("dr_txt_driving", RE_DRIVING),
        _mk_txt_lf("dr_txt_static_veto", RE_DRIVING_STATIC_VETO, polarity=NEG),
        _mk_evt_lf("dr_evt_not_fall", EVT_FALL_LOWER_LEVEL, polarity=NEG),
    ],

    # ---- WORK AUTHORISATION ----------------------------------------------
    # WARNING: near-zero support in SIR (permit language appears in ~3 rows).
    # Kept for schema completeness; expect it to be unusable until real OIL
    # UA/UC text is available, where permit language is abundant.
    "work_authorisation": [
        _mk_txt_lf("wa_txt_permit", RE_PERMIT),
    ],
}


# ==========================================================================
# FIT
# ==========================================================================

def fit_rule(df: pd.DataFrame, rule: str, lfs, outdir: Path,
             min_lfs_for_labelmodel: int = 3):
    """Fit one binary LabelModel for one IOGP rule.

    Rules with <3 LFs fall back to deterministic OR-aggregation, because the
    LabelModel needs overlap between functions to estimate accuracies and
    silently degrades to majority vote without it.
    """
    applier = PandasLFApplier(lfs=lfs)
    L = applier.apply(df, progress_bar=False)

    summary = LFAnalysis(L=L, lfs=lfs).lf_summary()
    summary.to_csv(outdir / f"lf_{rule}.csv")

    coverage = float((L != -1).any(axis=1).mean())
    n_pos_lfs = sum(1 for f in lfs if "not_" not in f.name)

    if n_pos_lfs >= min_lfs_for_labelmodel:
        lm = LabelModel(cardinality=2, verbose=False)
        lm.fit(L_train=L, n_epochs=400, seed=RANDOM_SEED, progress_bar=False)
        probs = lm.predict_proba(L)[:, 1]
        method = "labelmodel"
    else:
        # deterministic fallback: any positive LF fires -> 0.9, else 0.05
        any_pos = (L == POS).any(axis=1)
        probs = np.where(any_pos, 0.90, 0.05)
        method = "rule_or_fallback"

    # rows where nothing fired at all -> mark abstain, not negative
    nothing_fired = ~(L != -1).any(axis=1)
    probs = probs.astype(float)
    probs[nothing_fired] = np.nan

    return probs, dict(rule=rule, n_lfs=len(lfs), n_pos_lfs=n_pos_lfs,
                       coverage=round(coverage, 4), method=method,
                       pos_rate=round(float(np.nanmean(probs > 0.5)), 4))


def run(csv_path: str, outdir: str = "./out_lsr"):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)

    df = load(csv_path)          # no temporal_split -- label everything

    results, support = {}, []
    for rule, lfs in LFS_BY_RULE.items():
        probs, meta = fit_rule(df, rule, lfs, out)
        results[rule] = probs
        support.append(meta)
        print(f"[{rule:26s}] cov={meta['coverage']:.3f}  "
              f"pos={meta['pos_rate']:.3f}  {meta['method']}")

    lsr = pd.DataFrame(results)
    lsr.insert(0, "id", df["id"].values)
    lsr["domain_tier"] = df["domain_tier"].values
    lsr["narrative"] = df["narrative"].values

    # primary rule = highest-probability rule, if any clears 0.5.
    # NaN means "no LF fired for that rule" -> treat as 0 for the argmax only.
    prob_cols = list(RULES)
    filled = lsr[prob_cols].fillna(0.0)
    mx = filled.max(axis=1)
    lsr["primary_rule"] = np.where(mx > 0.5, filled.idxmax(axis=1), "unmapped")
    lsr["n_rules_tagged"] = (filled > 0.5).sum(axis=1)

    lsr.to_parquet(out / "lsr_labels.parquet", index=False)
    pd.DataFrame(support).to_csv(out / "lsr_support.csv", index=False)

    print("\n=== primary rule distribution ===")
    print(lsr["primary_rule"].value_counts().to_string())
    print("\n=== multi-label degree ===")
    print(lsr["n_rules_tagged"].value_counts().sort_index().to_string())
    print("\n=== tier-1 O&G primary rule distribution ===")
    print(lsr[lsr.domain_tier == 1]["primary_rule"].value_counts().to_string())

    return lsr


if __name__ == "__main__":
    import sys
    run(csv_path="January2015toNovember2025.csv")