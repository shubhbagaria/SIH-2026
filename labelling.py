"""
SIF-potential weak labelling for OSHA Severe Injury Reports (SIR),
scoped to Oil & Gas operational relevance.

Pipeline:
    load -> clean -> tag O&G relevance -> apply LFs -> LabelModel -> soft labels

Outputs:
    train_weak.parquet   narrative + sif_weak_label (+ metadata)
    L_matrix.npy         raw LF vote matrix
    lf_analysis.csv      per-LF coverage / overlap / conflict
"""

from __future__ import annotations

import re
import numpy as np
import pandas as pd

from snorkel.labeling import labeling_function, PandasLFApplier, LFAnalysis
from snorkel.labeling.model import LabelModel

# --------------------------------------------------------------------------
# Label space
# --------------------------------------------------------------------------
ABSTAIN, NOT_SIF, SIF = -1, 0, 1

RANDOM_SEED = 42


# ==========================================================================
# SECTION 1 -- OIL & GAS DOMAIN SCOPE
# ==========================================================================
# The O&G-only slice of SIR is ~3.7k rows: too small to fine-tune a
# transformer. So we train on the full corpus but (a) tag every row with a
# domain-relevance tier, (b) restrict the *positive* energy classes to
# mechanisms that actually occur on upstream/midstream O&G sites, and
# (c) add O&G-specific equipment/process labelling functions.
#
# Tier 1 = core petroleum operations
# Tier 2 = adjacent process/energy industries with transferable hazards
# Tier 3 = everything else (still trained on, down-weighted at eval)
# --------------------------------------------------------------------------

NAICS_TIER1 = (
    "211",      # oil & gas extraction
    "213111",   # drilling oil & gas wells
    "213112",   # support activities for oil & gas
    "23712",    # oil & gas pipeline / structure construction
    "324",      # petroleum & coal product manufacturing (refining)
    "486",      # pipeline transportation
    "2212",     # natural gas distribution
)

NAICS_TIER2 = (
    "325",      # chemical manufacturing
    "2211",     # electric power generation
    "2213",     # water/sewage (process plant analogue)
    "21",       # mining, quarrying (heavy extraction)
    "2373",     # heavy civil construction
    "4247",     # petroleum merchant wholesalers
    "4861",     # crude pipeline
    "4862",     # gas pipeline
)


def tag_domain_tier(naics: str) -> int:
    s = str(naics) if pd.notna(naics) else ""
    if s.startswith(NAICS_TIER1):
        return 1
    if s.startswith(NAICS_TIER2):
        return 2
    return 3


# ==========================================================================
# SECTION 2 -- OIICS ENERGY MAPPING (upstream/midstream O&G framing)
# ==========================================================================
# Event = mechanism of energy transfer. Source = the object involved.
# NEVER use Nature or Part of Body: those describe the OUTCOME and would
# rebuild the severity-based triage the problem statement rejects.
# --------------------------------------------------------------------------

# --- HIGH-ENERGY event prefixes, each mapped to an O&G hazard frame --------
EVT_ELECTRICAL      = ("51",)              # switchgear, MCC, wellsite power
EVT_CAUGHT_RUNNING  = ("64", "65")         # rotating eqpt: pumps, drawworks, compressors
EVT_VEHICLE_STRIKE  = ("24", "25", "26")   # rig-move traffic, forklifts, lease roads
EVT_CAUGHT_VEHICLE  = ("27",)              # caught between vehicle and structure
EVT_FALL_LOWER      = ("41", "43")         # derrick, tank top, pipe rack (height-gated)
EVT_FIRE_EXPLOSION  = ("31",)              # ignition of vapours/gases -- core O&G risk

# --- LOW-ENERGY event prefixes -------------------------------------------
EVT_SAME_LEVEL      = ("42",)              # slip/trip on level ground
EVT_HELD_OBJECT     = ("62",)              # injured by object worker was holding
EVT_ENV_HEAT        = ("53",)              # environmental heat (excluded, see note)
EVT_OVEREXERTION    = ("71", "72", "73")   # manual handling / bodily reaction
EVT_VIOLENCE_ANIMAL = ("11", "12", "13", "14")   # violence, animals, self-inflicted

# --- Fall height bands present verbatim in EventTitle ---------------------
FALL_LOW_BANDS  = ("less than 6 feet",)
FALL_HIGH_BANDS = ("6 to 10 feet", "11 to 15 feet", "16 to 20 feet",
                   "21 to 25 feet", "25 feet or more", "more than 30 feet")

# --- O&G equipment vocabulary (matched against SourceTitle + narrative) ---
OG_HIGH_ENERGY_SOURCES = (
    "crane", "derrick", "drilling", "drill pipe", "tong", "elevator",
    "blowout", "wellhead", "christmas tree", "pressure vessel", "compressor",
    "pump jack", "pumping unit", "separator", "heater treater", "flare",
    "pipeline", "tank battery", "coiled tubing", "wireline", "workover",
    "top drive", "mud pump", "kelly", "swivel", "catwalk", "pipe rack",
    "forklift", "man lift", "boom", "hoist", "winch", "scaffold",
    "excavator", "backhoe", "trencher", "vacuum truck", "frac", "pig",
)

# WARNING: OIICS "Source" records what the person CONTACTED, not what caused
# the event. Someone who falls off a roof onto concrete gets Source="Floor".
# Landing surfaces (floor, ground, stairs, ladders) were originally listed
# here and made this LF vote NOT_SIF on 433 of 839 fall-from-height rows,
# producing an 84.6% miss rate on falls. They are deliberately excluded.
OG_LOW_ENERGY_SOURCES = (
    "hand tool", "knife", "wrench", "office", "chair", "door",
)

def _s(v) -> str:
    return str(v) if pd.notna(v) else ""


def _evt(x) -> str:
    return _s(x.event_code)


def _txt(x) -> str:
    return _s(x.narrative).lower()


def _src(x) -> str:
    return (_s(x.source_title) + " " + _s(x.secondary_source_title)).lower()


# ==========================================================================
# SECTION 3 -- LABELLING FUNCTIONS
# ==========================================================================

# --------------------------------------------------------------------------
# 3A. Structured OIICS functions -- high coverage, high accuracy.
#     These carry the label. ~82% of rows.
# --------------------------------------------------------------------------

@labeling_function()
def lf_evt_electrical(x):
    """Direct electrical exposure. O&G: switchgear, VFDs, wellsite power."""
    return SIF if _evt(x).startswith(EVT_ELECTRICAL) else ABSTAIN


@labeling_function()
def lf_evt_caught_running_equipment(x):
    """Caught in running machinery -- the dominant mechanical-energy hazard
    on rigs and compressor stations.

    Gated on injury extent because OIICS does not encode energy magnitude:
    a limb drawn into rollers is fatal-potential, a pinched fingertip is not.
    Minor-extremity cases ABSTAIN rather than voting NOT_SIF, since a finger
    injury can still occur inside a genuinely high-energy event.
    """
    if _evt(x)[:2] not in EVT_CAUGHT_RUNNING:
        return ABSTAIN
    t = _txt(x)
    if RE_MAJOR_ENTANGLE.search(t):
        return SIF
    if RE_MINOR_EXTREMITY.search(t):
        return ABSTAIN
    return SIF


@labeling_function()
def lf_evt_vehicle_strike(x):
    """Pedestrian struck by vehicle/mobile plant. Lease roads, rig moves,
    forklift traffic -- a top-three fatality mechanism in upstream O&G."""
    return SIF if _evt(x)[:2] in EVT_VEHICLE_STRIKE else ABSTAIN


@labeling_function()
def lf_evt_caught_between_vehicle(x):
    """Caught between vehicle and fixed object -- crush, line of fire."""
    return SIF if _evt(x).startswith(EVT_CAUGHT_VEHICLE) else ABSTAIN


@labeling_function()
def lf_evt_fire_explosion(x):
    """Ignition of vapours, gases or liquids. Highest-consequence O&G event
    class; always fatal-potential regardless of recorded outcome."""
    return SIF if _evt(x).startswith(EVT_FIRE_EXPLOSION) else ABSTAIN


# --- negative-class structured functions ---------------------------------


@labeling_function()
def lf_evt_environmental_heat(x):
    """Environmental heat exposure. DOCUMENTED EXCLUSION: heat illness is a
    real hazard but is not an energy-transfer mechanism and maps to no IOGP
    Life-Saving Rule, so it is treated as non-SIF for this taxonomy."""
    return NOT_SIF if _evt(x).startswith(EVT_ENV_HEAT) else ABSTAIN


# --------------------------------------------------------------------------
# 3B. O&G equipment / source functions -- medium coverage
# --------------------------------------------------------------------------

@labeling_function()
def lf_src_og_high_energy(x):
    """Source object is heavy O&G plant: rig equipment, cranes, pressure
    vessels, mobile plant."""
    blob = _src(x)
    return SIF if any(k in blob for k in OG_HIGH_ENERGY_SOURCES) else ABSTAIN


@labeling_function()
def lf_src_low_energy(x):
    """Source is a hand tool or fixed low-energy object.

    Vetoes on any fall to lower level: for those events the Source field
    describes the landing surface, which says nothing about the energy of
    the fall itself.
    """
    if _evt(x)[:2] in ("41", "43"):          # fall to lower level
        return ABSTAIN
    blob = _src(x)
    if any(k in blob for k in OG_HIGH_ENERGY_SOURCES):
        return ABSTAIN                       # defer to the high-energy LF
    return NOT_SIF if any(k in blob for k in OG_LOW_ENERGY_SOURCES) else ABSTAIN


# --------------------------------------------------------------------------
# 3C. O&G process-hazard text functions -- low coverage, high precision.
#     These are the ones that transfer to OIL's own report vocabulary.
# --------------------------------------------------------------------------

RE_PRESSURE = re.compile(
    r"\b(pressuriz\w*|under pressure|hydraulic (line|hose|fluid)|"
    r"pneumatic|air receiver|relief valve|psi\b|stored energy|"
    r"steam (line|leak)|blowdown|depressuriz\w*)", re.I)

RE_EXPLOSION = re.compile(
    r"\b(explo(de|ded|sion|ding)|ruptur\w+|burst|blew (up|apart|out)|"
    r"detonat\w+|over-?pressuriz\w+|flash fire|deflagrat\w+|"
    r"catastrophic failure|vessel failure|shrapnel|projectile)\b", re.I)

RE_HYDROCARBON = re.compile(
    r"\b(crude|condensate|hydrocarbon|natural gas|methane|propane|butane|lpg|"
    r"h2s|hydrogen sulfide|sour gas|flammable (vapou?r|gas|liquid)|"
    r"lel\b|flash fire|vapou?r cloud|gas release|ignit\w+)", re.I)

RE_CONFINED = re.compile(
    r"\b(confined space|entered (the )?(tank|vessel|silo|sump|pit|manhole)|"
    r"inside (the )?(tank|vessel|silo|separator)|manhole|"
    r"tank (cleaning|entry)|vessel entry|oxygen deficien\w+)", re.I)

RE_SUSPENDED = re.compile(
    r"\b(suspended load|beneath the (load|boom|bucket)|under (the )?(crane|boom|load|hoist)|"
    r"hoisted|being lifted|rigging (failed|slipped)|sling (broke|failed|slipped)|"
    r"load shifted|swing radius|drop zone|tag ?line)", re.I)

RE_ENERGIZED = re.compile(
    r"\b(energiz\w+|live (wire|circuit|conductor|electrical|line)|"
    r"arc[- ]?flash|not (locked|tagged) out|lock ?out|tag ?out|\bloto\b|"
    r"isolat(ion|ed|e) (was )?not|failed to isolate|de-?energiz\w* (was )?not|"
    r"\d{3,}\s*volt|\d+\s*kv\b)", re.I)

RE_HOTWORK = re.compile(
    r"\b(hot work|weld(ing|er)?|cutting torch|oxy-?acetylene|grind(ing|er)|"
    r"plasma cut|spark|open flame|burn(ing)? bar)", re.I)

RE_EXCAVATION = re.compile(
    r"\b(trench|excavat\w+|cave-?in|shoring|benching|"
    r"pipeline (ditch|right of way)|bell hole)", re.I)

# NOTE: this LF is deliberately conservative. Generic drilling jargon
# (slips, tongs, kick, elevators) collides with ordinary English -- "slip"
# matches "slipped", which is the single most common word in this corpus and
# would flip every slip-and-fall record to SIF. Only unambiguous multi-word
# or domain-exclusive terms are kept, each with a trailing word boundary.
RE_WELL_OPS = re.compile(
    r"\b(blowout preventer|blow out preventer|well control|"
    r"drill(ing)? (pipe|string|collar|rig|floor)\b|"
    r"tripping (in|out) of the hole|"
    r"coiled tubing|wireline\b|snubbing unit|workover rig|"
    r"frac(k)?ing|frac tank|frac pump|"
    r"pump ?jack\b|pumping unit\b|derrick\b|monkey ?board\b|racking board|"
    r"top drive\b|mud pump\b|mud tank|shale shaker|"
    r"christmas tree\b|wellhead\b|casing head|"
    r"heater treater|separator vessel|tank battery|"
    r"gas lift|rod string|polished rod|"
    r"pig launcher|pig receiver|pipeline pig)\b", re.I)

RE_HEIGHT_NUM = re.compile(
    r"(?:fell|fall\w*|dropped)\D{0,30}?(\d{1,3})\s*(?:feet|foot|ft)\b", re.I)

# OIICS 64xx/65xx lumps "arm pulled into rollers" together with "fingertip
# in a hopper door". Both are mechanical entanglement; only one can kill.
# 93.8% of the 20,696 finger/thumb narratives were scoring >0.5 SIF, so the
# narrative is used to separate them by energy magnitude.
RE_MINOR_EXTREMITY = re.compile(r"\b(finger|fingertip|thumb|nail)\b", re.I)

RE_MAJOR_ENTANGLE = re.compile(
    r"\b(arm|hand|leg|foot|body|torso|hair|clothing|sleeve|glove)\b[^.]{0,40}"
    r"\b(pulled|drawn|caught|entangled|wrapped|dragged|amputat\w+)\b", re.I)

RE_FALL_ANY_HEIGHT = re.compile(
    r"\b(fell|fall\w*) (from|off|through|out of|into) (a |an |the )?"
    r"(roof|attic|rafter|ceiling|skylight|scaffold|ladder|platform|lift|"
    r"catwalk|walkway|beam|truck|trailer|tank|derrick|mezzanine|"
    r"opening|hole|edge|balcony|stair\w*|silo|bin|shaft|pit)"
    r"|\bfell (approximately |about |roughly )?\d+\s*(feet|foot|ft)\b"
    r"|\bfell to the (ground|floor|concrete|level below|surface below)\b"
    r"|\blanding on the (ground|floor|concrete)\b"
    r"|\bfell (down |)(a |an |the )?(stairs|stairway|steps|embankment|slope)\b",
    re.I)

RE_CHEMICAL_EXPOSURE = re.compile(
    r"\b(caustic|corrosiv\w+|acid\b|alkali|ammonia|chlorine|"
    r"toxic (gas|vapou?r|fume)|asphyxiat\w+|oxygen deficien\w+|"
    r"inhal(ed|ation) (of )?(fume|vapou?r|gas|chemical)|"
    r"chemical (burn|splash|exposure|release)|"
    r"(splashed|sprayed) (with|by) (a |an |the )?(chemical|acid|caustic)|"
    r"molten (metal|sulfur|sulphur|slag))\b", re.I)

RE_MACHINE_ENTANGLE = re.compile(
    r"\b(caught in (a |an |the )?(machine|conveyor|roller|auger|belt|gear|"
    r"chain|drive|shaft|impeller|mixer|press)|"
    r"(pulled|drawn|dragged) into (a |an |the )?(machine|roller|conveyor|auger)|"
    r"(arm|hand|leg|hair|clothing|sleeve) (caught|entangled|wrapped) in|"
    r"rotating (equipment|shaft|drum|roller))\b", re.I)

RE_VEHICLE_STRIKE = re.compile(
    r"\b(struck by (a |an |the )?(forklift|truck|vehicle|loader|trailer|tractor|"
    r"excavator|dozer|skid ?steer|man ?lift|backhoe|crane|cart|tug)|"
    r"(run|ran) over by|backed (into|over) (the |a |an )?(employee|worker|him|her)|"
    r"pinned (between|by) (a |an |the )?(vehicle|truck|forklift|trailer)|"
    r"crushed by (a |an |the )?(vehicle|truck|forklift|trailer))\b", re.I)

RE_FALLING_OBJECT_STRIKE = re.compile(
    r"\b(struck by (a |an |the )?(falling|dropped|swinging|shifting)|"
    r"crushed by (a |an |the )?(falling|load|bundle|object|beam|pipe)|"
    r"(object|load|bundle|beam|pipe|panel|sheet|form|block|drum|coil) "
    r"(fell|dropped|slid|toppled) (and |onto |on )|"
    r"fell (onto|on top of) (the )?(employee|worker|him|her)|"
    r"pinned \w{0,12}(worker|employee)s? (underneath|beneath|under)|"
    r"(tire|rim|cylinder|vessel|hose) (exploded|burst|blew))\b", re.I)


@labeling_function()
def lf_txt_falling_object_strike(x):
    """Object falls onto a person. Only 32% of these were scoring >0.5 --
    dropped objects are a leading fatality mechanism and were being
    suppressed by the fall-dominant label model."""
    return SIF if RE_FALLING_OBJECT_STRIKE.search(_txt(x)) else ABSTAIN

RE_THERMAL_BURN = re.compile(
    r"\b(burn(s|ed|ing)? (from|to|on) (his|her|the|their)|"
    r"sustained burns|suffered burns|second[- ]degree|third[- ]degree|"
    r"scald(ed|ing)?|steam burn|molten|hot (oil|water|metal|fluid|gas))\b", re.I)


@labeling_function()
def lf_txt_thermal_burn(x):
    """Thermal injury without an explicit hot-work verb. Caught none of the
    O&G line tie-in and strainer-removal burn cases."""
    return SIF if RE_THERMAL_BURN.search(_txt(x)) else ABSTAIN


@labeling_function()
def lf_txt_machine_entanglement(x):
    """Limb or body drawn into rotating/driven machinery."""
    return SIF if RE_MACHINE_ENTANGLE.search(_txt(x)) else ABSTAIN


@labeling_function()
def lf_txt_vehicle_strike(x):
    """Pedestrian struck, run over or pinned by mobile plant."""
    return SIF if RE_VEHICLE_STRIKE.search(_txt(x)) else ABSTAIN


@labeling_function()
def lf_txt_pressure_energy(x):
    """Stored / process pressure release."""
    return SIF if RE_PRESSURE.search(_txt(x)) else ABSTAIN


@labeling_function()
def lf_txt_hydrocarbon(x):
    """Flammable or toxic hydrocarbon involvement -- the defining O&G
    process hazard. Fatal-potential by definition."""
    return SIF if RE_HYDROCARBON.search(_txt(x)) else ABSTAIN


@labeling_function()
def lf_txt_confined_space(x):
    """Confined space entry -- IOGP Life-Saving Rule."""
    return SIF if RE_CONFINED.search(_txt(x)) else ABSTAIN


@labeling_function()
def lf_txt_suspended_load(x):
    """Personnel in the line of fire of a suspended or shifting load."""
    return SIF if RE_SUSPENDED.search(_txt(x)) else ABSTAIN


@labeling_function()
def lf_txt_energized_or_loto(x):
    """Live electrical work or energy-isolation failure."""
    return SIF if RE_ENERGIZED.search(_txt(x)) else ABSTAIN


@labeling_function()
def lf_txt_hot_work(x):
    """Hot work -- ignition source in a hydrocarbon environment."""
    return SIF if RE_HOTWORK.search(_txt(x)) else ABSTAIN


@labeling_function()
def lf_txt_excavation(x):
    """Trench / excavation -- engulfment and cave-in potential."""
    return SIF if RE_EXCAVATION.search(_txt(x)) else ABSTAIN


@labeling_function()
def lf_txt_well_operations(x):
    """Drilling / workover / well-intervention equipment in play."""
    return SIF if RE_WELL_OPS.search(_txt(x)) else ABSTAIN


@labeling_function()
def lf_txt_explosion(x):
    """Explosion, rupture or violent pressure release. Highest-consequence
    event class in petroleum operations; 38% were uncovered entirely."""
    return SIF if RE_EXPLOSION.search(_txt(x)) else ABSTAIN

@labeling_function()
def lf_txt_chemical_exposure(x):
    """Toxic, corrosive or asphyxiant exposure -- a high-energy class in the
    chemical sense, distinct from hydrocarbon-specific vocabulary."""
    return SIF if RE_CHEMICAL_EXPOSURE.search(_txt(x)) else ABSTAIN

RE_ELEVATED_WORK_SURFACE = re.compile(
    r"\b(from|off) (a |the |an )?(ladder|roof|scaffold|staging|"
    r"aerial lift|man ?lift|scissor lift|boom lift|catwalk|"
    r"mezzanine|elevated platform|beam|truss|joist|rafter)\b"
    r"|\b(descending|climbing|working from) (a |an |the )?"
    r"(ladder|roof|scaffold|lift)\b", re.I)

@labeling_function()
def lf_fall_unified(x):
    """All fall evidence in ONE function. Three separate fall LFs agreeing
    perfectly made the LabelModel over-trust them and demote every other
    energy class -- vehicle strikes dropped to 2.9%, explosions to 10.4%."""
    e = _evt(x)
    t = _txt(x)

    if e[:2] in ("41", "43"):
        title = _s(x.event_title).lower()
        if any(b in title for b in FALL_LOW_BANDS):
            return NOT_SIF
        if any(b in title for b in FALL_HIGH_BANDS):
            return SIF

    m = RE_HEIGHT_NUM.search(t)
    if m:
        try:
            return SIF if int(m.group(1)) >= 6 else NOT_SIF
        except ValueError:
            pass

    if RE_FALL_ANY_HEIGHT.search(t) or RE_ELEVATED_WORK_SURFACE.search(t):
        return SIF
    return ABSTAIN


# --------------------------------------------------------------------------
# 3D. Control-state functions -- very low coverage on SIR (<1%), but they
#     are the ones that will fire heavily on OIL's own UA/UC text, where
#     "what control was missing" IS the content of the report.
# --------------------------------------------------------------------------

RE_CONTROL_FAIL = re.compile(
    r"\b(no (harness|lanyard|fall protection|guard|barricade|permit|"
    r"gas test|standby|attendant|ppe)|"
    r"guard(ing)? (had been |was )?(removed|missing|bypassed|not in place)|"
    r"interlock (bypassed|disabled|defeated)|"
    r"(was|were) not (wearing|tied off|clipped|anchored|isolated|barricaded)|"
    r"without (a )?(permit|harness|isolation|gas test)|"
    r"permit (expired|not obtained)|"
    r"safety device (bypassed|removed|disabled))", re.I)

RE_NEGATED_CONTROL = re.compile(
    r"\b(not|never|failed to|without|absent|missing|neglected to)\b[^.]{0,40}?"
    r"\b(lock|tag|isolat\w*|guard|barricad\w*|anchor|clip|tie off|"
    r"test|permit|inspect|secure|de-?energiz\w*)", re.I)


@labeling_function()
def lf_txt_control_absent(x):
    """Explicit statement that a control was absent or removed."""
    return SIF if RE_CONTROL_FAIL.search(_txt(x)) else ABSTAIN


@labeling_function()
def lf_txt_negated_control(x):
    """Negation-scoped control failure ('was not isolated', 'failed to
    barricade'). Regex proxy -- replace with spaCy dependency parsing for
    production; see note in README."""
    return SIF if RE_NEGATED_CONTROL.search(_txt(x)) else ABSTAIN


# --------------------------------------------------------------------------
# 3E. Explicit low-energy negatives from text
# --------------------------------------------------------------------------

RE_LOW_ENERGY_TXT = re.compile(
    r"\b(tripped over|tripped on|stumbled over|"
    r"slipped on (the |a )?(floor|ice|water|wet|snow|mat|rug|step)|"
    r"lost (his|her|their) balance while walking|"
    r"fell (to|on) the (floor|ground)\b(?! below)|"
    r"walking (down|through|in|across) the|"
    r"stepped off (the )?(curb|kerb)|parking lot|"
    r"strain(ed|ing)? (his|her|their) (back|shoulder|neck)|"
    r"repetitive motion|lifting a (box|bag|tray|patient)|"
    r"paper ?cut|cut (his|her|their) (finger|hand) (on|with) a "
    r"(knife|blade|box cutter))"
    r"|\b(stumbled|lost (his|her|their) (balance|footing))\b[^.]{0,25}\bfell\b", re.I)



RE_MINOR_PINCH = re.compile(
    r"\b(finger|fingertip|thumb|nail)\b[^.]{0,60}"
    r"\b(pinch\w*|caught|crushed|amputat\w+|lacerat\w+)\b", re.I)


@labeling_function()
def lf_txt_minor_extremity_only(x):
    """Fingertip injury that is the ENTIRE event.

    Now vetoes on any other high-energy indicator, and on OIICS families that
    carry their own energy (vehicles, electrical, falls, fire). Previously
    voted NOT_SIF on ~20k rows and anchored the whole model negative.
    """
    e = _evt(x)
    if e[:2] in ("24", "25", "26", "27", "31", "41", "43", "51"):
        return ABSTAIN
    t = _txt(x)
    if (RE_MAJOR_ENTANGLE.search(t) or RE_PRESSURE.search(t)
            or RE_HYDROCARBON.search(t) or RE_ENERGIZED.search(t)
            or RE_EXPLOSION.search(t) or RE_CHEMICAL_EXPOSURE.search(t)
            or RE_FALL_ANY_HEIGHT.search(t)):
        return ABSTAIN
    return NOT_SIF if RE_MINOR_PINCH.search(t) else ABSTAIN

@labeling_function()
def lf_low_energy_unified(x):
    """All low-energy evidence in ONE function, mirroring lf_fall_unified.

    Fragmenting the negatives across five LFs left each too weak to outvote
    the positives after the fall LFs were collapsed -- tripping over laundry
    reached 0.82. Vetoes first on any high-energy indicator so a genuine
    hazard is never suppressed.
    """
    t = _txt(x)

    # veto: never call low-energy if real energy is present
    if (RE_FALL_ANY_HEIGHT.search(t) or RE_ELEVATED_WORK_SURFACE.search(t)
            or RE_VEHICLE_STRIKE.search(t) or RE_MACHINE_ENTANGLE.search(t)
            or RE_EXPLOSION.search(t) or RE_CHEMICAL_EXPOSURE.search(t)
            or RE_PRESSURE.search(t) or RE_ENERGIZED.search(t)
            or RE_HYDROCARBON.search(t) or RE_FALLING_OBJECT_STRIKE.search(t)
            or RE_THERMAL_BURN.search(t)):
        return ABSTAIN

    e = _evt(x)
    if e[:2] in EVT_VIOLENCE_ANIMAL:
        return NOT_SIF
    if e[:3] == "622" or e[:2] in ("42", "71", "72", "73") or e[:2] == "53":
        return NOT_SIF

    if RE_LOW_ENERGY_TXT.search(t) or RE_MINOR_PINCH.search(t):
        return NOT_SIF
    return ABSTAIN


LFS = [
    # 3A structured
    lf_evt_electrical,
    lf_evt_caught_running_equipment,
    lf_evt_vehicle_strike,
    lf_evt_caught_between_vehicle,
    lf_evt_fire_explosion,
    lf_fall_unified,
    lf_evt_environmental_heat,
    lf_txt_machine_entanglement,
    lf_txt_vehicle_strike,
    lf_txt_falling_object_strike,
    # 3B source
    lf_src_og_high_energy,
    lf_src_low_energy,
    # 3C O&G process text
    lf_txt_pressure_energy,
    lf_txt_hydrocarbon,
    lf_txt_confined_space,
    lf_txt_suspended_load,
    lf_txt_energized_or_loto,
    lf_txt_hot_work,
    lf_txt_excavation,
    lf_txt_well_operations,
    lf_txt_explosion,
    lf_txt_chemical_exposure,
    lf_txt_thermal_burn,
    # 3D control state
    lf_txt_control_absent,
    lf_txt_negated_control,
    # 3E low-energy negatives
    lf_low_energy_unified,
    lf_txt_minor_extremity_only,
]


# ==========================================================================
# SECTION 4 -- LOADING & CLEANING
# ==========================================================================

COLMAP = {
    "ID": "id",
    "EventDate": "event_date",
    "Employer": "employer",
    "Primary NAICS": "naics",
    "Final Narrative": "narrative",
    "Event": "event_code",
    "EventTitle": "event_title",
    "Source": "source_code",
    "SourceTitle": "source_title",
    "Secondary Source Title": "secondary_source_title",
    "Hospitalized": "hospitalized",
    "Amputation": "amputation",
}


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, low_memory=False)
    df = df.rename(columns=COLMAP)

    keep = [c for c in COLMAP.values() if c in df.columns]
    df = df[keep].copy()

    # Titles in this file have inconsistent leading spaces and doubled
    # separators -- normalise whitespace, but always key logic off the
    # numeric CODE, never the title string.
    for c in ("event_title", "source_title", "secondary_source_title"):
        if c in df:
            df[c] = df[c].fillna("").str.replace(r"\s+", " ", regex=True).str.strip()

    df["narrative"] = (df["narrative"].fillna("")
                       .str.replace(r"\s+", " ", regex=True).str.strip())

    df["event_date"] = pd.to_datetime(df["event_date"], errors="coerce")
    df["domain_tier"] = df["naics"].apply(tag_domain_tier)
    df["n_words"] = df["narrative"].str.split().str.len()

    # drop uninformative stubs
    before = len(df)
    df = df[df["n_words"] >= 8].reset_index(drop=True)
    print(f"[load] {before:,} rows -> {len(df):,} after dropping <8-word narratives")

    return df


# def temporal_split(df: pd.DataFrame):
#     """Split by time AND employer. Random splits leak near-duplicate
#     narratives from the same establishment across folds."""
#     train = df[df.event_date < "2023-01-01"]
#     val   = df[(df.event_date >= "2023-01-01") & (df.event_date < "2024-07-01")]
#     test  = df[df.event_date >= "2024-07-01"]

#     train_emp = set(train.employer.dropna())
#     val  = val[~val.employer.isin(train_emp)]
#     test = test[~test.employer.isin(train_emp)]

#     print(f"[split] train={len(train):,}  val={len(val):,}  test={len(test):,}"
#           f"  (employer-disjoint)")
#     return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# ==========================================================================
# SECTION 5 -- RUN
# ==========================================================================

def run(csv_path: str, outdir: str = "."):
    from pathlib import Path
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)

    df = load(csv_path)

    print(f"[domain] tier1(core O&G)={int((df.domain_tier==1).sum()):,}  "
          f"tier2(adjacent)={int((df.domain_tier==2).sum()):,}  "
          f"tier3(other)={int((df.domain_tier==3).sum()):,}")

    applier = PandasLFApplier(lfs=LFS)

    print("\n[apply] labelling functions -> all rows")
    L_all = applier.apply(df)

    # ---- diagnostics -----------------------------------------------------
    summary = LFAnalysis(L=L_all, lfs=LFS).lf_summary()
    summary.to_csv(out / "lf_analysis.csv")
    print("\n" + "=" * 78)
    print("LF ANALYSIS")
    print("=" * 78)
    print(summary.to_string())

    covered = (L_all != -1).any(axis=1)
    print(f"\n[coverage] any-LF coverage: {covered.mean():.1%}")
    if covered.mean() < 0.85:
        print("[warn] coverage below 0.85 -- add LFs before training downstream")

    # ---- label model -----------------------------------------------------
    print("\n[fit] LabelModel")
    label_model = LabelModel(cardinality=2, verbose=False)
    label_model.fit(L_train=L_all, n_epochs=500, seed=RANDOM_SEED,
                    class_balance=[0.45, 0.55])

    p_all = label_model.predict_proba(L_all)[:, 1]

    # Rows where every LF abstained get NaN, not a number. The LabelModel
    # returns its class prior for them, which is a guess dressed as an answer
    # -- an interpersonal-violence report scored 0.97 that way.
    p_all[~covered] = np.nan

    df["sif_weak_label"] = p_all
    df["sif_covered"] = covered

    pos_rate = np.nanmean(p_all > 0.5)
    print(f"[balance] P(SIF>0.5)          = {pos_rate:.1%}")
    print(f"[balance] tier-1 O&G subset   = "
          f"{(df.loc[df.domain_tier==1,'sif_weak_label']>0.5).mean():.1%}")

    # ---- majority-vote sanity baseline -----------------------------------
    mv = np.where(
        (L_all == SIF).sum(1) > (L_all == NOT_SIF).sum(1), 1,
        np.where((L_all == NOT_SIF).sum(1) > (L_all == SIF).sum(1), 0, -1))
    pred = np.where(np.isnan(p_all), -1, (np.nan_to_num(p_all) > 0.5).astype(int))
    both = (mv != -1) & (pred != -1)
    print(f"[sanity] LabelModel vs majority-vote agreement: "
          f"{(pred[both] == mv[both]).mean():.1%}")

    # ---- export ----------------------------------------------------------
    cols = ["id", "event_date", "employer", "naics", "domain_tier",
            "narrative", "n_words", "sif_weak_label", "sif_covered"]

    df[cols].to_parquet(out / "all_weak.parquet", index=False)
    np.save(out / "L_all.npy", L_all)

    print(f"\n[export] all_weak.parquet  rows={len(df):,}  "
          f"labelled={int(covered.sum()):,}  uncovered={int((~covered).sum()):,}")
    print("[note] split temporally at the BERT training stage, not here")

    return label_model, df


def validate_against_gold(label_model, gold_csv: str):
    """Run once the 500-row gold set exists. Gate: >=0.85 proceed,
    0.70-0.85 proceed but report noise, <0.70 fix LFs first."""
    from sklearn.metrics import classification_report, confusion_matrix

    gold = pd.read_csv(gold_csv)          # needs: narrative cols + gold_sif
    L_gold = PandasLFApplier(lfs=LFS).apply(gold)
    pred = (label_model.predict_proba(L_gold)[:, 1] > 0.5).astype(int)
    y = gold["gold_sif"].astype(int)

    print(confusion_matrix(y, pred))
    print(classification_report(y, pred, target_names=["NOT_SIF", "SIF"], digits=3))
    print(f"agreement = {(pred == y).mean():.3f}")


if __name__ == "__main__":
    import sys
    run("January2015toNovember2025.csv",
        outdir="./out")