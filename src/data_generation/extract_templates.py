"""Extract command templates from ATCOSIM and UWB-ATCC controller transcripts (rules only).

Rules: values -> typed slots, command words -> HDG / ALT / SPD / DCT, callsign at the start,
spoken order -> template; identical templates are counted per dataset.
"""
import sys, re, collections
import pandas as pd

# ---------------------------------------------------------------- vocabulary
NUMW = set("zero one two three tree four five fife six seven eight nine niner ten eleven twelve thirteen fourteen "
           "fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand".split())
NATO = set("alfa alpha bravo charlie delta echo foxtrot golf hotel india juliett juliet kilo lima mike november oscar papa "
           "quebec romeo sierra tango uniform victor whiskey xray yankee zulu".split())
UNITS = {"feet", "knots", "degrees", "knot"}
TAILS = [("or", "less"), ("or", "more"), ("or", "greater"), ("or", "above"), ("or", "below")]
MULTI = r"\b(st prex|saint prex|la tour du pin|tour du pin|zurich east|trasa dingen)\b"
EXTRA_FIX = {"tango", "st_prex", "saint_prex", "la_tour_du_pin", "tour_du_pin", "zurich_east", "trasa_dingen"}
AB = {"heading": "HDG", "altitude": "ALT", "speed": "SPD", "direct_to": "DCT"}

BACK = {  # command words allowed just before the value (rule 4)
    "heading": set("turn left right heading of fly continue maintain present on to a and now".split()),
    "altitude": set("climb descend climbing descending maintain to flight level altitude and stop expedite cleared now "
                    "further initially when ready via correction".split()),
    "speed": set("reduce increase reducing increasing speed to maintain mach number your minimum maximum high and now "
                 "indicated keep point decimal set up fly continue cruising make".split()),
    "direct_to": set("proceed direct to inbound cleared route fly own navigation and now continue then after turn left "
                     "right set course resume".split()),
}
KEYWORD = {"heading": "heading", "level": "altitude", "fl": "altitude", "altitude": "altitude", "speed": "speed",
           "mach": "speed", "maintain": "altitude", "climb": "altitude", "descend": "altitude", "climbing": "altitude",
           "descending": "altitude", "reduce": "speed", "increase": "speed", "reducing": "speed", "increasing": "speed"}
LINK = ("to", "flight", "now", "number", "of", "correction", "point", "decimal")
GROUP = [(r"\b(climb|descend)\b", "<CLIMB/DESCEND>"), (r"\b(climbing|descending)\b", "<CLIMBING/DESCENDING>"),
         (r"\b(left|right)\b", "<LEFT/RIGHT>"), (r"\b(reduce|increase)\b", "<REDUCE/INCREASE>"),
         (r"\b(reducing|increasing)\b", "<REDUCING/INCREASING>"), (r"\bor (less|more|greater|above|below)\b", "or <LESS/MORE>")]
FIX_STOP = set("to the a and point of for when ready then via direct inbound proceed heading flight level runway climb "
               "descend maintain contact praha prague radar tower approach ground information squawk speed knots left "
               "right turn on course own navigation track is now please thank you thanks report confirm say again correct "
               "affirm negative roger wilco standby expect cleared continue present approved request until after before "
               "at or with good bye land landing back final miles short sector".split())
CS_NOT = set("""level heading speed contact squawk runway decimal qnh information frequency degrees knots feet flight climb
descend maintain turn left right direct to and on for with is are at the a now point fl mach number wind one two three four
five six seven eight nine zero radar tower approach ground praha rhein zurich geneva milan milano munich wien bratislava
warsaw ruzyne brno langen control center sector arrival departure final miles minutes time track via after correction or
ten twenty thirty forty fifty sixty seventy eighty ninety in by of you your we report expect cleared reduce increase until
above below from than at least more less thousand hundred bye tschuss good morning afternoon evening day hello roger
identified call back again""".split())
CS_BAD = set("about affirm be break confirm descent east fifteen it line navigation negative no passing prex rate reims "
             "marseille paris squawking triple way altitude approved approximately check class down fix follow ils info "
             "maximum next ok proceed stand taxi taxiway till touchdown traffic untill munchen krakow vienna airbus boeing "
             "squak".split())


# ---------------------------------------------------------------- rule 1: values
PHONETIC = NATO | {"fox"}
DIRECT_STOP = {"turn", "climb", "descend", "flight", "level", "and", "now", "contact", "maintain", "to", "then",
               "thereafter", "afterwards", "expect", "further", "route", "routing", "sorry", "correction", "after",
               "when", "please", "is", "for", "via", "own", "navigation", "if", "or", "bye", "good", "squawk", "report",
               "on", "with", "a", "the", "ah", "your", "again", "no", "as", "that", "this", "heading", "left", "right",
               "runway"}
MULTIWORD = ["la tour du pin", "st prex", "zurich east", "tour du pin"]


def clean_words(text):
    """lower-case words, without markup, cut-off words, and numbers that were corrected"""
    t = (text or "").lower()
    t = re.sub(r"<ot>.*?</ot>|<fl>.*?</fl>|\[[^\]]*\]", " ", t)
    t = re.sub(r"~(\w)", r"\1", t).replace("@", "")
    out = []
    for w in t.split():
        if w.endswith("="):
            continue
        if w in ("correction", "sorry"):
            while out and (out[-1] in NUMW or out[-1] in {"ah", "ahm", "ehm", "of", "to", "is", "at", "the", "and"}):
                out.pop()
            continue
        out.append(w)
    return out


def fix_after_direct(words):
    """the last fix name said after "direct (to)" in a line, or None"""
    text, val = " ".join(words), None
    for m in re.finditer(r"\bdirect\b", text):
        rest = text[m.end():].split()
        while rest and rest[0] in ("to", "ah"):
            rest = rest[1:]
        if not rest:
            continue
        joined = " ".join(rest)
        hit = next((f for f in MULTIWORD if joined.startswith(f)), None)
        if hit:
            val = hit.replace(" ", "_"); continue
        if rest[0] in PHONETIC:                   # spelled identifier (handled by tokenize) or a single letter
            letters = []
            for w in rest:
                if w in PHONETIC: letters.append(w[0])
                else: break
            val = "".join(letters) if len(letters) >= 2 else rest[0]
            continue
        if rest[0] in DIRECT_STOP or rest[0] in NUMW or len(rest[0]) < 3:
            continue
        val = rest[0]
    return val


def learn_fixes(texts):
    fixes = set()
    for t in texts:                                   # fixes named after "direct"
        v = fix_after_direct(clean_words(t))
        if v and v not in PHONETIC and "_" not in v:
            fixes.add(v)
    for t in texts:                                   # fixes named after proceed / inbound
        for m in re.finditer(r"\b(?:direct|proceed|inbound)(?: direct)?(?: to)? ([a-z]+)", t):
            w = m.group(1)
            if w not in FIX_STOP and w not in NUMW and w not in NATO and len(w) >= 3:
                fixes.add(w)
    return fixes


def tokenize(text, fixes):
    t = re.sub(r"\bspeed ?(bird|way)\b", r"speed\1", text.lower().replace("-", " ")).split()
    out, i = [], 0
    while i < len(t):
        if t[i] in NUMW:
            j = i
            while j < len(t) and t[j] in NUMW:
                j += 1
            out.append("<N>"); i = j; continue
        out.append("<FIX>" if t[i] in fixes else t[i]); i += 1
    res, i = [], 0                                    # spelled fix after direct/to/inbound/proceed (2-5 letters)
    while i < len(out):
        if out[i] in NATO and res and res[-1] in ("direct", "to", "inbound", "proceed"):
            j = i
            while j < len(out) and out[j] in NATO and j - i < 5:
                j += 1
            if j - i >= 2:
                res.append("<FIX>"); i = j; continue
        res.append(out[i]); i += 1
    return res


# ---------------------------------------------------------------- rules 2, 4, 5: commands and phrases
def phrase(toks, i, cmd):
    s = i
    while s - 1 >= 0 and toks[s - 1] in BACK[cmd] and i - s < 6:
        s -= 1
    e = i + 1
    if e < len(toks) and toks[e] in UNITS:
        e += 1
    if e + 1 < len(toks) and (toks[e], toks[e + 1]) in TAILS:
        e += 2
    words = list(toks[s:e])
    if toks[i] == "<N>":                              # give the number its type
        if cmd == "altitude":
            words[i - s] = "<ALT_FT>" if i + 1 < len(toks) and toks[i + 1] == "feet" else "<ALT_FL>"
        elif cmd == "heading":
            words[i - s] = "<HDG>"
        elif cmd == "speed":
            words[i - s] = "<MACH>" if ("mach" in toks[s:i] or toks[i - 1] in ("decimal", "point")) else "<SPD>"
    p = " ".join(words)
    for a, b in GROUP:
        p = re.sub(a, b, p)
    return p


def find_cmds(toks):
    out = []
    for i, w in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        prev = toks[max(0, i - 3):i]
        cmd = None
        if w == "<N>":
            if nxt == "degrees":
                continue                                           # relative turn
            if nxt in ("knots", "knot") and ("wind" in toks[max(0, i - 6):i] or (i > 0 and toks[i - 1] == "degrees")):
                continue                                           # wind report
            if nxt == "feet" and ((i + 2 < len(toks) and toks[i + 2] in ("per", "higher", "lower", "above", "below"))
                                  or "rate" in toks[max(0, i - 6):i]):
                continue                                           # rate of climb/descent, or traffic "1000 feet higher"
            if nxt in ("knots", "knot"):
                cmd = "speed"
            elif nxt == "feet":
                cmd = "altitude"
            else:
                j = i - 1
                while j >= 0 and i - j <= 3 and toks[j] in LINK:
                    j -= 1
                cmd = KEYWORD.get(toks[j]) if j >= 0 else None
        elif (w == "<FIX>"
              and nxt not in ("sector", "radar", "control", "tower", "approach", "center", "centre", "information",
                              "ground", "departure", "arrival", "one", "two", "three")
              and not (prev and prev[-1] == "contact")
              and (any(p in ("direct", "inbound", "proceed", "course", "navigation", "cleared") for p in prev)
                   or ("to" in prev and any(p in ("turn", "left", "right", "cleared") for p in prev)))):
            cmd = "direct_to"
        if cmd:
            out.append((i, cmd, phrase(toks, i, cmd)))
    return out


# ---------------------------------------------------------------- rule 3: callsign
def airline_words(texts, allfix):
    c = collections.Counter()
    for t in texts:
        w = re.sub(r"\bspeed ?(bird|way)\b", r"speed\1", t).split()
        for i in range(len(w) - 1):
            if (w[i] not in CS_NOT and w[i] not in NATO and w[i + 1] in (NUMW | NATO | {"triple", "double"})
                    and w[i].isalpha() and len(w[i]) >= 2):
                c[w[i]] += 1
    return {w for w, n in c.items() if n >= 3 and w not in CS_BAD and w not in allfix}


def find_callsign(raw, airlines):
    for i, w in enumerate(raw):
        if w in airlines and i + 1 < len(raw) and (raw[i + 1] in NUMW or raw[i + 1] in NATO or raw[i + 1] in ("triple", "double")):
            return i
    if len(raw) >= 3 and all(x in NATO for x in raw[:3]):
        return 0
    j = 0
    while j < len(raw) and raw[j] in ("roger", "and", "ok", "okay", "so", "yes"):
        j += 1
    k = j
    while k < len(raw) and raw[k] in NUMW:
        k += 1
    if 2 <= k - j <= 4 and k < len(raw) and raw[k] not in ("decimal", "point", "feet", "knots", "degrees", "thousand", "hundred"):
        return j
    return None


# ---------------------------------------------------------------- rules 6, 7: order, template, counts
def line_templates(d, name, fixes, airlines):
    out = []
    for _, r in d.iterrows():
        t = r.transcription
        toks = tokenize(re.sub(MULTI, lambda m: m.group(1).replace(" ", "_"), t), fixes | EXTRA_FIX)
        cmds = find_cmds(toks)
        if not cmds:
            continue
        raw = re.sub(r"\bspeed ?(bird|way)\b", r"speed\1", t.lower()).split()
        cs = find_callsign(raw, airlines)
        items = [(i / len(toks), AB[c], p) for i, c, p in cmds]
        if cs is not None:
            items.append((cs / len(raw) - 1e-9, "CS", "<CS>"))
        items.sort()
        order, parts, slots = [], [], []
        for _, c, p in items:
            if c not in order:
                order.append(c)
            parts.append(p)
            if c == "CS":
                slots.append("CS")
            else:
                slots += [s.strip("<>") for s in re.findall(r"<(?:ALT_FL|ALT_FT|HDG|SPD|MACH|FIX)>", p)]
                slots += [s.strip("<>") for s in re.findall(r"<[A-Z]+/[A-Z]+>", p)]
        out.append(dict(dataset=name, id=r.id, transcription=t, order=" → ".join(order),
                        n_commands=len([o for o in order if o != "CS"]), template=" ".join(parts), slots="; ".join(slots)))
    return pd.DataFrame(out)


def read_transcripts(path):
    """read a transcript CSV; its text column may be called transcription or text"""
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "transcription" not in d.columns:
        if "text" not in d.columns:
            sys.exit(f"{path}: needs a 'transcription' or 'text' column; it has {list(d.columns)}")
        d = d.rename(columns={"text": "transcription"})
    if "id" not in d.columns:
        sys.exit(f"{path}: needs an 'id' column; it has {list(d.columns)}")
    return d


def main(atcosim_csv, uwb_csv, out_csv="template_to_generate.csv"):
    a = read_transcripts(atcosim_csv)
    u = read_transcripts(uwb_csv)
    u = u[u.id.str.endswith("_AT")]                               # controller lines only
    fa, fu = learn_fixes(a.transcription), learn_fixes(u.transcription)
    allfix = fa | fu
    lines = pd.concat([line_templates(a, "atcosim", fa, airline_words(a.transcription, allfix)),
                       line_templates(u, "uwb_atcc_controller", fu, airline_words(u.transcription, allfix))],
                      ignore_index=True)
    g = lines.groupby(["order", "n_commands", "template", "slots"])
    T = g.dataset.value_counts().unstack(fill_value=0).reindex(columns=["atcosim", "uwb_atcc_controller"], fill_value=0)
    T.columns = ["count_atcosim", "count_uwb"]
    T["total"] = T.sum(axis=1)
    T["example_id"] = g.id.first()
    T["example_sentence"] = g.transcription.first()
    T = T.reset_index()
    T["order_total"] = T.groupby("order").total.transform("sum")
    T["weight"] = (T.total / T.order_total).round(4)
    T = T.sort_values(["n_commands", "order_total", "total"], ascending=[True, False, False])
    T = T[["order", "n_commands", "template", "slots", "count_atcosim", "count_uwb", "total", "weight",
           "order_total", "example_id", "example_sentence"]]
    assert T.total.sum() == len(lines), "template counts do not add up to the number of command lines"
    assert (T.groupby("order").weight.sum().round(2) == 1).all(), "weights within an order do not sum to 1"
    T.to_csv(out_csv, index=False)
    print(f"{len(lines)} command lines -> {len(T)} templates in {T.order.nunique()} orders, saved to {out_csv}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--atcosim", required=True)
    ap.add_argument("--uwb", required=True)
    ap.add_argument("--out", default="template_to_generate.csv")
    a = ap.parse_args()
    main(a.atcosim, a.uwb, a.out)
