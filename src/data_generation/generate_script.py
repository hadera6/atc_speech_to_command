"""Generate the recording script: templates filled with airlines, fixes and values (slot filling).

Steps: command mix -> template choice (count^ALPHA) -> callsign form -> slot values from balanced bags
-> spoken text + label. Same seed + same config = same script.
"""
CONFIG = dict(
    # ---- files -------------------------------------------------------------------------------------
    TEMPLATE_CSV   = "data/template_to_generate.csv",          # paths from the repo folder
    OUT_CSV        = "data/generated_script_extra_12000.csv",  # original: "data/generated_script.csv"
    OUT_PDF        = "data/generated_script_extra_12000.pdf",  # original: "data/generated_script.pdf"     # recording script for the speakers (set MAKE_PDF False to skip)
    MAKE_PDF       = True,

    # ---- size and randomness -----------------------------------------------------------------------
    N_LINES        = 12000,                      # original 4,500 script: 4500
    SEED           = 43,                         # original 4,500 script: 42; same seed + same config = same script
    EXCLUDE_CSV    = "data/generated_script.csv",  # original: None; earlier script: its sentences are not repeated, ids continue after it
    LINES_PER_TAKE = 25,

    # ---- command mix: share of lines per combination (order inside a combination follows the data) -
    MIX = {
        "ALT": 18, "HDG": 16, "DCT": 16, "SPD": 15,
        "ALT + DCT": 7, "ALT + HDG": 6, "ALT + SPD": 5, "HDG + SPD": 4, "DCT + HDG": 4, "DCT + SPD": 4,
        "ALT + DCT + SPD": 1.5, "ALT + HDG + SPD": 1.5, "ALT + DCT + HDG": 1, "DCT + HDG + SPD": 1,
    },

    # ---- template choice ---------------------------------------------------------------------------
    ALPHA              = 0.9,    # softening power: 1 = real proportions, 0 = all equal
    MIN_TEMPLATE_COUNT = 1,      # ignore templates seen fewer times than this in the data
    SKIP_REPEATED_WORDS = True,  # ignore templates with a word said twice in a row (hesitation, "direct to to")
    SKIP_MULTI_FIX     = True,   # True = ignore templates with two or more fixes in a row ("proceed BAMAS PIVIR")
    MIN_PER_TEMPLATE   = 1,      # every kept template used at least this often (only if there are enough lines)
    COMPOSE_BELOW      = 1,      # build a combination by joining single templates if it has fewer real templates
    COMPOSE_JOINERS    = ["", "and"],   # word put between joined commands ("" = nothing), picked evenly

    # ---- callsign ----------------------------------------------------------------------------------
    CALLSIGN_SHARE = 0.90,       # share of lines that start with a callsign
    CS_ALPHA       = 0.9,        # softening for the callsign forms below
    CS_PATTERNS = {              # real counts in the controller lines of ATCOSIM + UWB-ATCC
        "airline+digits": 9921, "airline+digits+letters": 1095, "airline+1digit+letters": 873,
        "registration": 724, "digits_only": 262, "airline+letters": 31,
    },
    # lengths: every entry is used equally often, so repeat a value to make it more common
    CS_DIGITS      = [2, 3, 3, 3, 4, 4],  # digits in a flight number: 17% 2, 50% 3, 33% 4 (real data: 7 / 56 / 37%)
    CS_LETTERS     = [1, 2],              # letters after the digits: half 1, half 2 (real data: 983 / 873 lines)
    REG_LETTERS    = [3, 3, 5],           # letters in a registration: 67% 3, 33% 5 (real data: 479 / 225 lines)
    # 40 airlines for Nuernberg: spoken words (lower case) -> official radio callsign (label)
    # callsigns: FAA Order JO 7340.2 ch.3 sec.3 (ICAO Doc 8585); 3 marked "check" are not confirmed there
    AIRLINES = {
        # --- 23 airlines that fly to Nuernberg (Wikipedia, Nuremberg Airport, 30 Nov 2026) ---
        "aegean": "AEGEAN", "air cairo": "AIR CAIRO",                    # Air Cairo: check
        "air france": "AIRFRANS", "air serbia": "AIR SERBIA",
        "anatolia": "ANATOLIA",                                          # AJet: check (Wikipedia: ANATOLIAN)
        "speed bird": "SPEEDBIRD", "corendon": "CORENDON", "easy": "EASY", "eurowings": "EUROWINGS",
        "freebird air": "FREEBIRD AIR", "ivory": "IVORY", "klm": "KLM", "lufthansa": "LUFTHANSA",
        "marabu": "MARABU", "mavi": "MAVI", "nesma": "NESMA", "sunturk": "SUNTURK", "ryan air": "RYANAIR",
        "sky up": "SKYUP", "sun express": "SUNEXPRESS",                  # SunExpress: check
        "turkish": "TURKISH", "vueling": "VUELING", "wizz air": "WIZZAIR",
        # --- 13 large airlines passing through ---
        "austrian": "AUSTRIAN", "condor": "CONDOR", "dolomiti": "DOLOMITI", "delta": "DELTA",
        "american": "AMERICAN", "etihad": "ETIHAD", "ocean": "OCEAN", "iberia": "IBERIA", "lot": "LOT",
        "swiss": "SWISS", "emirates": "EMIRATES", "united": "UNITED", "qatari": "QATARI",
        # --- 4 cargo / military ---
        "fedex": "FEDEX", "postman": "POSTMAN", "reach": "REACH", "german air force": "GERMAN AIR FORCE",
    },

    # ---- fixes: 50 nearest five-letter fixes to EDDN (DFS AIP ENR 4.4, AIRAC 26 NOV 2026; ANZON, DINKU left out)
    # + 10 nearest VORs (3_12_VOR_Beacons_Nuremberg.pdf). name as spoken -> (label, spelled code or None).
    # Beacons with a code are said by name or spelled.
    FIXES = {
        # 50 five-letter fixes, nearest first (TENLO 3.9 km ... ANORA 72.2 km)
        "tenlo": ("TENLO", None), "rodog": ("RODOG", None), "kemes": ("KEMES", None), "inbed": ("INBED", None), "kegos": ("KEGOS", None),
        "amosa": ("AMOSA", None), "exiti": ("EXITI", None), "petix": ("PETIX", None), "eksos": ("EKSOS", None), "pivir": ("PIVIR", None),
        "odegu": ("ODEGU", None), "damja": ("DAMJA", None), "anela": ("ANELA", None), "upala": ("UPALA", None), "alaxa": ("ALAXA", None),
        "ermel": ("ERMEL", None), "mooce": ("MOOCE", None), "dosis": ("DOSIS", None), "bolsi": ("BOLSI", None), "sukad": ("SUKAD", None),
        "kepom": ("KEPOM", None), "letku": ("LETKU", None), "aspat": ("ASPAT", None), "bamas": ("BAMAS", None), "talal": ("TALAL", None),
        "dodas": ("DODAS", None), "ibaga": ("IBAGA", None), "debhi": ("DEBHI", None), "redni": ("REDNI", None), "unkul": ("UNKUL", None),
        "rekdi": ("REKDI", None), "nibil": ("NIBIL", None), "tonsu": ("TONSU", None), "ereto": ("ERETO", None), "bembo": ("BEMBO", None),
        "akanu": ("AKANU", None), "golmo": ("GOLMO", None), "ertes": ("ERTES", None), "nogra": ("NOGRA", None), "borep": ("BOREP", None),
        "rodis": ("RODIS", None), "barob": ("BAROB", None), "lonli": ("LONLI", None), "lupox": ("LUPOX", None), "ratip": ("RATIP", None),
        "barsu": ("BARSU", None), "sulus": ("SULUS", None), "takut": ("TAKUT", None), "levbu": ("LEVBU", None), "anora": ("ANORA", None),
        # 10 VORs, nearest first (ERL 18 km ... MBG 134 km)
        "erlangen": ("ERL", "ERL"), "allersberg": ("ALB", "ALB"), "bayreuth": ("BAY", "BAY"), "kitzingen": ("KTG", "KTG"), "dinkelsbuehl": ("DKB", "DKB"),
        "wuerzburg": ("WUR", "WUR"), "walda": ("WLD", "WLD"), "cheb": ("OKG", "OKG"), "roding": ("RDG", "RDG"), "moosburg": ("MBG", "MBG"),
    },
    SPELL_BEACON_SHARE = 0.3,    # beacons: share said as spelled code ("delta kilo bravo") instead of name

    # ---- values (every value in a range is used equally often) ------------------------------------
    HDG_RANGE    = (1, 360, 1),         # headings 001-360 (never 000)
    FL_RANGE     = (50, 450, 10),       # flight levels FL050-FL450
    FT_RANGE     = (1000, 9000, 500),   # altitudes in feet
    SPD_RANGE    = (140, 350, 10),      # knots
    MACH_RANGE   = (60, 90, 1),         # mach .60 - .90
    LESS_MORE    = ["less", "more"],    # words for "or <LESS/MORE>"

    # ---- how the PDF shows the sentences (the CSV "text" column always stays lower case) -------------
    CAPITAL_AIRLINE = True,             # LUFTHANSA four three five ...
    CAPITAL_FIX     = True,             # ... proceed direct LETKU / DELTA KILO BRAVO
    PAUSE_MARKS     = True,             # "·" between callsign and each command: where to pause
    BOLD_CALLSIGN   = True,             # callsign in bold
    COLOR_NUMBERS   = True,             # numbers (values) in colour
    NUMBER_COLOR    = "#1F5FBF",
    FONT_SIZE       = 12,               # sentence text size in points (12 fits a take of 25 on one page)
    ONE_TAKE_PER_PAGE = True,           # each take of LINES_PER_TAKE sentences on its own page
    SHADE_ROWS      = True,             # light grey on every other line
    TICK_BOXES      = True,             # empty box at the end of each line to tick when recorded
)

# =====================================================================================================
import os, re, sys, csv, collections
import numpy as np
import pandas as pd

C = CONFIG
rng = np.random.default_rng(C["SEED"])
NATO = ["alfa", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliett", "kilo", "lima",
        "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey",
        "xray", "yankee", "zulu"]
LETTER = {w[0].upper(): w for w in NATO}
DIGIT = dict(enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "niner"]))
AB = {"heading": "HDG", "altitude": "ALT", "speed": "SPD", "direct_to": "DCT"}


# ----------------------------------------------------------------------------------------------- bags
class Bag:
    """values drawn without replacement from a shuffled pool; refilled (reshuffled) when empty"""
    def __init__(self, values):
        self.values, self.pool = list(values), []

    def draw(self, exclude=()):
        for _ in range(2):
            if not self.pool:
                self.pool = list(rng.permutation(np.array(self.values, dtype=object)))
            for j in range(len(self.pool) - 1, -1, -1):          # next value that is allowed here
                if self.pool[j] not in exclude:
                    return self.pool.pop(j)
            # only excluded values left: add a fresh shuffled round underneath and try again
            self.pool = list(rng.permutation(np.array(self.values, dtype=object))) + self.pool
        raise ValueError(f"no allowed value: everything in {self.values} is excluded")


def rng_values(lo, hi, step):
    return list(range(lo, hi + 1, step))


def weighted_counts(counts, n, alpha, minimum=0):
    """exact integer split of n by counts^alpha (largest remainder); minimum per item if n allows it"""
    c = np.asarray(counts, dtype=float)
    m = minimum if n >= minimum * len(c) else 0
    p = c ** alpha / np.sum(c ** alpha)
    rest = n - m * len(c)
    x = rest * p
    a = np.floor(x).astype(int)
    a[np.argsort(-(x - a))[: rest - a.sum()]] += 1
    return a + m


def even_bag(options, n):
    """exactly balanced list of n items over options, shuffled"""
    k = len(options)
    items = [options[i % k] for i in range(n)]
    return list(rng.permutation(np.array(items, dtype=object)))


# ----------------------------------------------------------------------------------------------- speech
def say_digits(n, width):
    return " ".join(DIGIT[int(d)] for d in str(n).zfill(width))


def say_feet(ft):
    th, hu = divmod(ft, 1000)
    words = [DIGIT[th], "thousand"] if th else []
    if hu:
        words += [DIGIT[hu // 100], "hundred"]
    return " ".join(words)


BAGS = {
    "HDG": Bag(rng_values(*C["HDG_RANGE"])),
    "ALT_FL": Bag(rng_values(*C["FL_RANGE"])),
    "ALT_FT": Bag(rng_values(*C["FT_RANGE"])),
    "SPD": Bag(rng_values(*C["SPD_RANGE"])),
    "MACH": Bag(rng_values(*C["MACH_RANGE"])),
    "FIX": Bag(list(C["FIXES"])),
    "FIX_MODE": Bag(["name"] * int(round(100 * (1 - C["SPELL_BEACON_SHARE"])))
                    + ["spell"] * int(round(100 * C["SPELL_BEACON_SHARE"])) or ["name"]),
    "CLIMB/DESCEND": Bag(["climb", "descend"]),
    "CLIMBING/DESCENDING": Bag(["climbing", "descending"]),
    "LEFT/RIGHT": Bag(["left", "right"]),
    "REDUCE/INCREASE": Bag(["reduce", "increase"]),
    "REDUCING/INCREASING": Bag(["reducing", "increasing"]),
    "LESS/MORE": Bag(C["LESS_MORE"]),
    "AIRLINE": Bag(list(C["AIRLINES"])),
    "DIGIT": Bag(list(range(10))),
    "LETTER": Bag(list(LETTER)),
    "CS_DIGITS": Bag(C["CS_DIGITS"]),
    "CS_LETTERS": Bag(C["CS_LETTERS"]),
    "REG_LETTERS": Bag(C["REG_LETTERS"]),
    "JOINER": Bag(C["COMPOSE_JOINERS"]),
}


def make_callsign(pattern):
    """returns (spoken, label, airline name or None)"""
    def digits(k, first_nonzero=True):
        ds = [BAGS["DIGIT"].draw(exclude={0} if (first_nonzero and i == 0) else ()) for i in range(k)]
        return ds

    def letters(k):
        return [BAGS["LETTER"].draw() for _ in range(k)]

    if pattern == "registration":
        ls = letters(BAGS["REG_LETTERS"].draw())
        return " ".join(LETTER[l] for l in ls), "".join(ls), None
    if pattern == "digits_only":
        ds = digits(BAGS["CS_DIGITS"].draw())
        return " ".join(DIGIT[d] for d in ds), "".join(map(str, ds)), None
    air = BAGS["AIRLINE"].draw()
    lab = C["AIRLINES"][air]
    if pattern == "airline+letters":
        ls = letters(BAGS["REG_LETTERS"].draw())
        return air + " " + " ".join(LETTER[l] for l in ls), f"{lab} {''.join(ls)}", air
    k = 1 if pattern == "airline+1digit+letters" else BAGS["CS_DIGITS"].draw()
    ds = digits(k)
    spoken, code = air + " " + " ".join(DIGIT[d] for d in ds), "".join(map(str, ds))
    if pattern in ("airline+digits+letters", "airline+1digit+letters"):
        ls = letters(BAGS["CS_LETTERS"].draw())
        spoken += " " + " ".join(LETTER[l] for l in ls)
        code += "".join(ls)
    return spoken, f"{lab} {code}", air


# ----------------------------------------------------------------------------------------------- templates
def command_set(order):
    return " + ".join(sorted(x for x in order.split(" → ") if x != "CS"))


def load_templates():
    if not os.path.exists(C["TEMPLATE_CSV"]):
        sys.exit(f"{C['TEMPLATE_CSV']} not found: run extract_templates.py first")
    T = pd.read_csv(C["TEMPLATE_CSV"])
    T = T[T.total >= C["MIN_TEMPLATE_COUNT"]].copy()
    if C["SKIP_REPEATED_WORDS"]:
        T = T[T.template.map(lambda t: re.search(r"\b(\w+) \1\b", t) is None)]
    if C["SKIP_MULTI_FIX"]:
        T = T[~T.template.str.contains("<FIX> <FIX>", regex=False)]
    T["set"] = T.order.map(command_set)
    T["has_cs"] = T.template.str.contains("<CS>")
    T["body"] = T.template.str.replace("<CS>", "", regex=False).str.split().str.join(" ")   # template without CS
    return T


def plan_lines(T):
    """list of (set, body, with_cs, source) with exact counts per combination and per template"""
    total = sum(C["MIX"].values())
    sets = list(C["MIX"])
    n_per_set = weighted_counts([C["MIX"][s] for s in sets], C["N_LINES"], 1.0)
    plan = []
    singles = {AB_: T[(T.set == AB_)].groupby("body").total.sum() for AB_ in ("ALT", "HDG", "SPD", "DCT")}
    for s, n in zip(sets, n_per_set):
        g = T[T.set == s].groupby("body").total.sum()           # same body with/without CS counted together
        if len(g) >= C["COMPOSE_BELOW"] and len(g) > 0:
            counts = weighted_counts(g.values, n, C["ALPHA"], C["MIN_PER_TEMPLATE"])
            bodies = [b for b, k in zip(g.index, counts) for _ in range(k)]
            src = ["data"] * len(bodies)
        else:                                                     # build from single-command templates
            parts = s.split(" + ")
            bodies, src = [], []
            for _ in range(n):
                order = list(rng.permutation(parts))
                chosen = []
                for p in order:
                    sg = singles[p]
                    w = sg.values.astype(float) ** C["ALPHA"]
                    part = rng.choice(sg.index.values, p=w / w.sum())
                    chosen.append(re.sub(r"^and ", "", part))            # the joiner decides about "and"
                j = BAGS["JOINER"].draw()
                bodies.append((" " + j + " " if j else " ").join(chosen))
                src.append("composed")
        cs_flags = [True] * int(round(n * C["CALLSIGN_SHARE"])) + [False] * (n - int(round(n * C["CALLSIGN_SHARE"])))
        cs_flags = list(rng.permutation(cs_flags))
        idx = list(rng.permutation(len(bodies)))
        plan += [(s, bodies[i], cs_flags[k], src[i]) for k, i in enumerate(idx)]
    order = rng.permutation(len(plan))
    return [plan[i] for i in order], dict(zip(sets, n_per_set))


# ----------------------------------------------------------------------------------------------- filling
CMD_OF = {"ALT_FL": "ALT", "ALT_FT": "ALT", "HDG": "HDG", "SPD": "SPD", "MACH": "SPD", "FIX": "DCT"}


VALUE_CMD = {"<ALT_FL>": "ALT", "<ALT_FT>": "ALT", "<HDG>": "HDG", "<SPD>": "SPD", "<MACH>": "SPD", "<FIX>": "DCT"}


def mark_pauses(toks):
    """insert "|" where one command ends and the next one starts (after value, unit and "or less")"""
    vals = [(i, VALUE_CMD[t]) for i, t in enumerate(toks) if t in VALUE_CMD]
    cut = set()
    for (i, c), (j, c2) in zip(vals, vals[1:]):
        if c == c2:
            continue                                   # e.g. two fixes of one route stay together
        e = i + 1
        if e < j and toks[e] in ("feet", "knots", "knot"):
            e += 1
        if e + 1 < j and toks[e] == "or" and toks[e + 1] == "<LESS/MORE>":
            e += 2
        cut.add(e)
    out = []
    for k, t in enumerate(toks):
        if k in cut:
            out.append("|")
        out.append(t)
    return out


def fill(body, with_cs, cs_pattern_bag):
    words, label = [], {"CS": "-", "HDG": "-", "ALT": "-", "SPD": "-", "DCT": "-"}
    toks = mark_pauses(body.split())
    used_fix = set()
    last_dir = None                     # the left/right said for the next heading
    cs_pattern, cs_spoken, airline, fixes_said = "", "", None, []
    if with_cs:
        # a digits-only callsign must not come right before a number ("three six nine two five zero knots")
        starts_with_number = toks and toks[0] in ("<SPD>", "<ALT_FL>", "<ALT_FT>", "<HDG>", "<MACH>")
        k = len(cs_pattern_bag) - 1
        while starts_with_number and k > 0 and cs_pattern_bag[k] == "digits_only":
            k -= 1
        cs_pattern = cs_pattern_bag.pop(k)
        spoken, lab, airline = make_callsign(cs_pattern)
        cs_spoken = spoken
        words.append(spoken)
        words.append("|")
        label["CS"] = lab
    for t in toks:
        if t == "|":
            if words and words[-1] != "|":
                words.append("|")
            continue
        if not (t.startswith("<") and t.endswith(">")):
            words.append(t); continue
        slot = t[1:-1]
        if slot == "LEFT/RIGHT":
            last_dir = BAGS[slot].draw(); words.append(last_dir)
        elif "/" in slot:
            words.append(BAGS[slot].draw())
        elif slot == "HDG":
            h = BAGS["HDG"].draw(); words.append(say_digits(h, 3))
            label["HDG"] = (last_dir[0].upper() if last_dir else "") + f"{h:03d}"; last_dir = None
        elif slot == "ALT_FL":
            fl = BAGS["ALT_FL"].draw(); words.append(say_digits(fl, 3)); label["ALT"] = str(fl * 100)
        elif slot == "ALT_FT":
            ft = BAGS["ALT_FT"].draw(); words.append(say_feet(ft)); label["ALT"] = str(ft)
        elif slot == "SPD":
            v = BAGS["SPD"].draw(); words.append(say_digits(v, 3)); label["SPD"] = str(v)
        elif slot == "MACH":
            v = BAGS["MACH"].draw(); words.append(say_digits(v, 2)); label["SPD"] = f"M.{v:02d}"
        elif slot == "FIX":
            name = BAGS["FIX"].draw(exclude=used_fix); used_fix.add(name)
            lab, code = C["FIXES"][name]
            if code and BAGS["FIX_MODE"].draw() == "spell":
                words.append(" ".join(LETTER[ch] for ch in code))
            else:
                words.append(name)
            fixes_said.append(words[-1])
            if label["DCT"] == "-":                    # first fix of the line is the direct-to target
                label["DCT"] = lab
        else:
            raise ValueError(f"unknown placeholder {t}")
    while words and words[-1] == "|":
        words.pop()
    shown = re.sub(r"\s+", " ", " ".join(words)).strip()                 # with "|" pause marks
    text = re.sub(r"\s+", " ", shown.replace("|", " ")).strip()
    lab = " ".join(f"{k} {label[k]}" for k in ("CS", "HDG", "ALT", "SPD", "DCT"))
    # display version for the PDF: capital airline and fix names (the callsign is always at the start)
    head, rest = (cs_spoken, shown[len(cs_spoken):]) if cs_spoken and shown.startswith(cs_spoken) else ("", shown)
    if C["CAPITAL_AIRLINE"] and airline and head.startswith(airline):
        head = airline.upper() + head[len(airline):]
    if C["CAPITAL_FIX"]:
        for f in fixes_said:
            rest = re.sub(r"(?<![a-z])" + re.escape(f) + r"(?![a-z])", f.upper(), rest, count=1)
    display = re.sub(r"\s*\|\s*", " · " if C["PAUSE_MARKS"] else " ", head + rest).strip()
    return text, lab, label, cs_pattern, display


# ----------------------------------------------------------------------------------------------- main
def main():
    T = load_templates()
    plan, n_per_set = plan_lines(T)
    n_cs = sum(1 for p in plan if p[2])
    cs_names = list(C["CS_PATTERNS"])
    cs_counts = weighted_counts([C["CS_PATTERNS"][k] for k in cs_names], n_cs, C["CS_ALPHA"])
    cs_pattern_bag = list(rng.permutation(np.array([k for k, m in zip(cs_names, cs_counts) for _ in range(m)], dtype=object)))

    # ---- sentences of an earlier script are not repeated; ids and takes continue after it
    old = pd.read_csv(C["EXCLUDE_CSV"]).text if C["EXCLUDE_CSV"] else pd.Series([], dtype=str)
    offset = len(old)
    rows, seen = [], set(old)
    cs_w = np.array([C["CS_PATTERNS"][k] for k in cs_names], dtype=float) ** C["CS_ALPHA"]
    cs_p, n_added_cs = cs_w / cs_w.sum(), 0
    for i, (s, body, with_cs, src) in enumerate(plan):
        for attempt in range(40):                      # avoid duplicate sentences
            use_cs = with_cs or attempt >= 20          # 20 tries failed without callsign: add one (more combinations)
            if attempt and use_cs and cs_pattern:
                cs_pattern_bag.append(cs_pattern)      # give the unused callsign form back
            if use_cs and not cs_pattern_bag:
                cs_pattern_bag.append(rng.choice(cs_names, p=cs_p))
            text, lab, parts, cs_pattern, display = fill(body, use_cs, cs_pattern_bag)
            if text not in seen:
                break
        if text in seen:                               # still not unique: stop, never keep a duplicate
            raise ValueError(f"could not make a unique sentence for line {i + 1}")
        n_added_cs += use_cs and not with_cs
        with_cs = use_cs
        seen.add(text)
        k = offset + i
        rows.append(dict(id=f"gen_{k + 1:05d}", take=k // C["LINES_PER_TAKE"] + 1, position=k % C["LINES_PER_TAKE"] + 1,
                         text=text, display_text=display, label=lab, callsign=parts["CS"], heading=parts["HDG"], altitude=parts["ALT"],
                         speed=parts["SPD"], direct_to=parts["DCT"], commands=s, cs_pattern=cs_pattern or "none",
                         template=("<CS> " if with_cs else "") + body, template_source=src))
    D = pd.DataFrame(rows)

    # ------------------------------------------------------------------- checks
    assert len(D) == C["N_LINES"], "wrong number of lines"
    assert D.text.is_unique, "duplicate sentence"
    assert not D.text.isin(old).any(), "a sentence of the earlier script was repeated"
    assert not D.text.str.contains("<").any(), "a placeholder was left in a sentence"
    assert (D.display_text.str.replace(" · ", " ", regex=False).str.lower() == D.text).all(), \
        "display text differs from the sentence (other than capitals and pause marks)"
    assert not D.text.str.contains(r"\d").any(), "a digit was left in a sentence (everything must be words)"
    for s, n in n_per_set.items():
        assert (D.commands == s).sum() == n, f"wrong count for {s}"
    for s in n_per_set:                                 # each command of the combination is in the label
        sub = D[D.commands == s]
        for c in s.split(" + "):
            col = {"ALT": "altitude", "HDG": "heading", "SPD": "speed", "DCT": "direct_to"}[c]
            assert (sub[col] != "-").all(), f"{s}: some lines have no {c} value"
    for _, r in D.iterrows():                          # every label value is really said in the sentence
        said = " " + r.text + " "
        if r.heading != "-":
            assert " " + say_digits(int(r.heading[-3:]), 3) + " " in said, (r.text, r.label)
            if r.heading[0] in "LR":
                assert {"L": " left ", "R": " right "}[r.heading[0]] in said, (r.text, r.label)
        if r.altitude != "-":
            a = int(r.altitude)
            assert (" " + say_digits(a // 100, 3) + " " in said) or (" " + say_feet(a) + " feet" in said), (r.text, r.label)
        if r.speed != "-":
            sp = (say_digits(int(r.speed[2:]), 2) if r.speed.startswith("M.") else say_digits(int(r.speed), 3))
            assert " " + sp + " " in said, (r.text, r.label)
        if r.direct_to != "-":
            names = [n for n, (lab, code) in C["FIXES"].items() if lab == r.direct_to]
            codes = [" ".join(LETTER[ch] for ch in code) for n, (lab, code) in C["FIXES"].items() if lab == r.direct_to and code]
            assert any(" " + x + " " in said for x in names + codes), (r.text, r.label)
    bad = D[(D.cs_pattern == "digits_only") & D.template.str.match(r"<CS> <(SPD|ALT_FL|ALT_FT|HDG|MACH)>")]
    assert bad.empty, "a digits-only callsign is directly followed by a number"
    print(f"OK: {len(D)} lines, {D.text.nunique()} unique sentences, all checks passed "
          "(counts per combination, no placeholders or digits left, every label value is said in its sentence)")

    # ------------------------------------------------------------------- summary
    print("\nLines per combination:"); print(D.commands.value_counts().reindex(list(C["MIX"])).to_string())
    print("\nLines containing each command:")
    for c, col in (("ALT", "altitude"), ("HDG", "heading"), ("SPD", "speed"), ("DCT", "direct_to")):
        print(f"  {c}: {(D[col] != '-').sum()}")
    print(f"\nCallsign: {(D.callsign != '-').sum()} lines;", D.cs_pattern.value_counts().to_dict())
    print("Fix use (min / max per fix):", D[D.direct_to != "-"].direct_to.value_counts().agg(["min", "max"]).to_dict())
    print("Templates used:", D.template.nunique(), "| composed lines:", (D.template_source == "composed").sum())
    if n_added_cs:
        print("Callsign added to make the sentence unique:", n_added_cs, "lines")

    D.to_csv(C["OUT_CSV"], index=False)
    outputs = [C["OUT_CSV"]]
    if C["MAKE_PDF"]:
        outputs.append(make_pdf(D))
    print("\nSaved:", ", ".join(outputs))
    return D


NUMBER_WORDS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "niner",
                "hundred", "thousand"}


def pdf_markup(display, has_callsign):
    """bold callsign and coloured numbers for the PDF (reportlab mini-HTML)"""
    head, sep, rest = display.partition(" · ") if (has_callsign and C["PAUSE_MARKS"]) else ("", "", display)
    if has_callsign and not C["PAUSE_MARKS"]:
        head, rest = "", display                      # without pause marks the callsign end is not marked
    out, run = [], []

    def flush():
        if run:
            txt = " ".join(run)
            out.append(f'<font color="{C["NUMBER_COLOR"]}">{txt}</font>' if C["COLOR_NUMBERS"] else txt)
            run.clear()
    for w in rest.split(" "):
        if w in NUMBER_WORDS:
            run.append(w)
        else:
            flush(); out.append(w)
    flush()
    body = " ".join(out)
    if head:
        head = f"<b>{head}</b>" if C["BOLD_CALLSIGN"] else head
        return head + sep + body
    return body


def make_pdf(D):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors
        from reportlab.lib.units import cm
    except ImportError:
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", "reportlab"], check=True)
        return make_pdf(D)
    st = getSampleStyleSheet()
    line = ParagraphStyle("line", parent=st["BodyText"], fontSize=C["FONT_SIZE"], leading=C["FONT_SIZE"] * 1.25)
    num = ParagraphStyle("num", parent=line, fontSize=C["FONT_SIZE"] - 3, textColor=colors.HexColor("#777777"))
    doc = SimpleDocTemplate(C["OUT_PDF"], pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                            topMargin=1.4 * cm, bottomMargin=1.4 * cm, title="ATC recording script")
    n_takes = int(D["take"].max())
    story = [Paragraph("ATC recording script", st["Title"]),
             Paragraph(f"{len(D)} sentences in {D['take'].nunique()} takes of {C['LINES_PER_TAKE']} "
                       f"(takes {D['take'].min()}-{n_takes}). Read every sentence exactly as "
                       "written, numbers digit by digit, at a normal controller pace"
                       + (", with a short pause at each ·" if C["PAUSE_MARKS"] else "") + ".", st["BodyText"]),
             Spacer(1, 8)]
    if C["ONE_TAKE_PER_PAGE"]:
        story.append(PageBreak())                     # title on its own page, then one take per page

    def box():
        b = Table([[""]], colWidths=[0.45 * cm], rowHeights=[0.45 * cm])
        b.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#555555"))]))
        return b

    width = A4[0] - 3.2 * cm
    for take, g in D.groupby("take"):
        story.append(Paragraph(f"Take {take}", st["Heading3"]))
        rows = []
        for p, t, cs in zip(g.position, g.display_text, g.callsign):
            row = [Paragraph(str(p), num), Paragraph(pdf_markup(t, cs != "-"), line)]
            if C["TICK_BOXES"]:
                row.append(box())
            rows.append(row)
        cols = [0.9 * cm, width - 0.9 * cm - (1.0 * cm if C["TICK_BOXES"] else 0)] + ([1.0 * cm] if C["TICK_BOXES"] else [])
        tb = Table(rows, colWidths=cols)
        style = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3),
                 ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                 ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#DDDDDD"))]
        if C["SHADE_ROWS"]:
            style.append(("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F2F4F7")]))
        tb.setStyle(TableStyle(style))
        story.append(tb)
        if take < n_takes:
            story.append(PageBreak() if C["ONE_TAKE_PER_PAGE"] else Spacer(1, 12))
    doc.build(story)
    return C["OUT_PDF"]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", default=C["TEMPLATE_CSV"])
    ap.add_argument("--out", default=C["OUT_CSV"])
    ap.add_argument("--pdf", default=None, help="also write the recording script as PDF")
    ap.add_argument("--n-lines", type=int, default=C["N_LINES"])
    ap.add_argument("--seed", type=int, default=C["SEED"])
    ap.add_argument("--exclude", default=C["EXCLUDE_CSV"], help="earlier script whose sentences must not be repeated")
    a = ap.parse_args()
    C.update(TEMPLATE_CSV=a.templates, OUT_CSV=a.out, MAKE_PDF=a.pdf is not None, OUT_PDF=a.pdf or C["OUT_PDF"],
             N_LINES=a.n_lines, SEED=a.seed, EXCLUDE_CSV=a.exclude)
    rng = np.random.default_rng(C["SEED"])            # the seed can come from the command line
    main()