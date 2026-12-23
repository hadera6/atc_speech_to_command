"""Frozen pre-trained ATC encoders (wav2vec 2.0, Whisper) + trained slot heads.

speech -> frozen encoder (run once, features saved) -> mix of 3 layers -> slot attention -> 20 slots -> command
"""
import argparse
import concurrent.futures as cf
import glob
import math
import os
import random
import re
import time

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import gc
import json
import shutil

# ----------------------------------------------------------------------------------------------- settings
MODELS = {
    "wav2vec2": dict(hf="Jzuluaga/wav2vec2-xls-r-300m-en-atc-uwb-atcc-and-atcosim", kind="wav2vec2"),
    "whisper": dict(hf="jlvdoorn/whisper-large-v2-atco2-asr-atcosim", kind="whisper"),
}
EPOCHS, MIN_EPOCHS, PATIENCE = 200, 60, 40
BATCH, LR, WEIGHT_DECAY, WARMUP = 32, 1e-3, 1e-2, 3
SEED = 0


# ----------------------------------------------------------------------------------------------- data
SR = 16000
FIELDS = ["callsign", "heading", "altitude", "speed", "direct_to"]
TAGS = ["CS", "HDG", "ALT", "SPD", "DCT"]


def load_data(clips_dir, labels_csv):
    """clips gen_XXXXX.wav + labels -> table with split (groups of 25: every 10th -> test, offset 5 -> val)"""
    S = pd.read_csv(labels_csv).set_index("id")
    ids = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(clips_dir, "gen_*.wav")))
    ids = [g for g in ids if re.fullmatch(r"gen_\d{5}", g) and g in S.index]
    D = pd.DataFrame({"id": ids, "group": [int(S.loc[g, "take"]) for g in ids]})
    D["split"] = np.where(D.group % 10 == 0, "test", np.where(D.group % 10 == 5, "val", "train"))
    truth = {g: {f: (None if str(S.loc[g, f]) in ("-", "nan") else str(S.loc[g, f])) for f in FIELDS} for g in ids}
    return D, S, truth


def load_audio(ids, clips_dir):
    def one(g):
        y, _ = librosa.load(os.path.join(clips_dir, f"{g}.wav"), sr=SR, mono=True)
        return g, y.astype(np.float32)
    with cf.ThreadPoolExecutor(16) as ex:
        return dict(ex.map(one, ids))


# ----------------------------------------------------------------------------------------------- slots
CHARS = "_0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"           # "_" = end of callsign
NC = 6
HDG_TYPES = ["none", "plain", "L", "R", "L+", "R+"]
SPD_TYPES = ["none", "knots", "mach", "plus", "minus"]
IGN = -100                                                   # no loss for this slot


def split_cs(cs):
    p = cs.split()
    return ("-", p[0]) if len(p) == 1 else (" ".join(p[:-1]), p[-1])


class Slots:
    """label <-> 20 slots: airline + 6 characters, heading 1+3, altitude 1+3, speed 1+3, fix"""

    def __init__(self, truth):
        self.airlines = ["-", "<unk>"] + sorted({split_cs(t["callsign"])[0] for t in truth.values() if t["callsign"]} - {"-"})
        self.fixes = ["<none>"] + sorted({t["direct_to"] for t in truth.values() if t["direct_to"]})
        self.slots = [("airline", len(self.airlines))] + [(f"cs_c{k + 1}", len(CHARS)) for k in range(NC)] + \
            [("hdg_type", len(HDG_TYPES))] + [(f"hdg_d{k}", 10) for k in (1, 2, 3)] + \
            [("alt_present", 2)] + [(f"alt_d{k}", 10) for k in (1, 2, 3)] + \
            [("spd_type", len(SPD_TYPES))] + [(f"spd_d{k}", 10) for k in (1, 2, 3)] + [("fix", len(self.fixes))]
        self.ix = {n: k for k, (n, _) in enumerate(self.slots)}
        self.sizes = [n for _, n in self.slots]

    def encode(self, t):
        ix, y = self.ix, [IGN] * len(self.slots)
        digits = lambda v: [int(c) for c in f"{int(v):03d}"]
        air, ident = split_cs(t["callsign"]) if t["callsign"] else ("-", "")
        y[ix["airline"]] = self.airlines.index(air) if air in self.airlines else 1
        for k, ch in enumerate((ident + "_" * NC)[:NC]):
            y[ix["cs_c1"] + k] = CHARS.index(ch)
        h = t["heading"]
        if h is None:
            y[ix["hdg_type"]] = 0
        else:
            ty = "plain" if h[0].isdigit() else (h[:2] if "+" in h else h[0])
            y[ix["hdg_type"]] = HDG_TYPES.index(ty)
            y[ix["hdg_d1"]:ix["hdg_d1"] + 3] = digits(re.sub(r"\D", "", h))
        a = t["altitude"]
        y[ix["alt_present"]] = int(a is not None)
        if a is not None:
            y[ix["alt_d1"]:ix["alt_d1"] + 3] = digits(int(a) // 100)
        s = t["speed"]
        if s is None:
            y[ix["spd_type"]] = 0
        else:
            ty = "mach" if s.startswith("M.") else "plus" if s[0] == "+" else "minus" if s[0] == "-" else "knots"
            y[ix["spd_type"]] = SPD_TYPES.index(ty)
            y[ix["spd_d1"]:ix["spd_d1"] + 3] = digits(re.sub(r"\D", "", s))
        y[ix["fix"]] = self.fixes.index(t["direct_to"]) if t["direct_to"] else 0
        return y

    def decode(self, y):
        ix, out = self.ix, dict.fromkeys(FIELDS)
        num = lambda a: int("".join(map(str, a)))
        ident = ""
        for k in range(NC):
            ch = CHARS[y[ix["cs_c1"] + k]]
            if ch == "_":
                break
            ident += ch
        air = self.airlines[y[ix["airline"]]]
        if ident:
            out["callsign"] = ident if air in ("-", "<unk>") else f"{air} {ident}"
        ty, v = HDG_TYPES[y[ix["hdg_type"]]], num(y[ix["hdg_d1"]:ix["hdg_d1"] + 3])
        if ty == "plain":
            out["heading"] = f"{v:03d}"
        elif ty in ("L", "R"):
            out["heading"] = f"{ty}{v:03d}"
        elif ty != "none":
            out["heading"] = f"{ty}{v}"
        if y[ix["alt_present"]] == 1:
            out["altitude"] = str(num(y[ix["alt_d1"]:ix["alt_d1"] + 3]) * 100)
        st, v = SPD_TYPES[y[ix["spd_type"]]], num(y[ix["spd_d1"]:ix["spd_d1"] + 3])
        if st == "knots":
            out["speed"] = str(v)
        elif st == "mach":
            out["speed"] = f"M.{v:02d}"
        elif st == "plus":
            out["speed"] = f"+{v}"
        elif st == "minus":
            out["speed"] = f"-{v}"
        if self.fixes[y[ix["fix"]]] != "<none>":
            out["direct_to"] = self.fixes[y[ix["fix"]]]
        return out


def label_str(f):
    return "  ".join(f"{t} {f[k]}" for t, k in zip(TAGS, FIELDS) if f[k] is not None) or "(nothing)"


# ----------------------------------------------------------------------------------------------- scores
def scores(P, truth, ids):
    T, Pp, out = [truth[g] for g in ids], [P[g] for g in ids], {}
    for f in FIELDS:
        said = [(t, p) for t, p in zip(T, Pp) if t[f] is not None]
        out[f + " (when said)"] = np.mean([t[f] == p[f] for t, p in said]) if said else float("nan")
    out["all 4 commands right"] = np.mean([all(t[f] == p[f] for f in FIELDS[1:]) for t, p in zip(T, Pp)])
    out["exact match (all 5)"] = np.mean([t == p for t, p in zip(T, Pp)])
    out["clips"] = len(ids)
    return out


def val_score(s):
    return (s["all 4 commands right"] + s["callsign (when said)"]) / 2


def save_test(P, conf, truth, S, ids, out_dir):
    R = scores(P, truth, ids)
    pd.Series(R, name="all speakers").to_csv(f"{out_dir}/test_results.csv")
    errs = [dict(id=g, text=S.loc[g, "text"], correct=label_str(truth[g]), predicted=label_str(P[g]),
                 confidence=round(conf[g], 2)) for g in ids if P[g] != truth[g]]
    pd.DataFrame(errs).to_csv(f"{out_dir}/test_errors.csv", index=False)
    print(f"test: all correct {R['exact match (all 5)']:.1%} | all 4 commands {R['all 4 commands right']:.1%} | "
          f"callsign {R['callsign (when said)']:.1%}")
    return R


# ----------------------------------------------------------------------------------------------- slot heads
def layer_picks(n_layers):
    """3 encoder layers: middle, 3/4, last (hidden_states[0] = input embeddings)"""
    return [n_layers // 2, (3 * n_layers) // 4, n_layers]


def pool2(h):
    """50 -> 25 frames per second"""
    T = h.shape[0] // 2 * 2
    return h[:T].reshape(T // 2, 2, *h.shape[1:]).mean(1) if T >= 2 else h


def slot_attention(h, valid_len, queries, key, heads):
    """one learned query per slot looks over the utterance -> one classifier per slot"""
    T = h.shape[1]
    pad = torch.arange(T, device=h.device)[None] >= valid_len.to(h.device)[:, None]
    s = torch.einsum("btd,sd->bst", key(h), queries) / math.sqrt(h.shape[-1])
    att = s.masked_fill(pad[:, None, :], -1e4).softmax(-1)
    ctx = torch.einsum("bst,btd->bsd", att, h)
    return [head(ctx[:, i]) for i, head in enumerate(heads)]


# ----------------------------------------------------------------------------------------------- features (once)
@torch.no_grad()
def extract(cfg, ids, clips_dir, out_dir, device):
    """run the frozen encoder over every clip; keep 3 layers at 25 frames/s (float16, one binary file)"""
    if os.path.exists(f"{out_dir}/index.json"):
        return
    os.makedirs(out_dir, exist_ok=True)
    dtype = torch.float16 if device == "cuda" else torch.float32
    load = lambda g: librosa.load(os.path.join(clips_dir, f"{g}.wav"), sr=SR, mono=True)[0].astype(np.float32)
    index, offset = {}, 0
    with open(f"{out_dir}/feats.bin", "wb") as f:
        if cfg["kind"] == "wav2vec2":
            from transformers import AutoFeatureExtractor, Wav2Vec2Model
            fe = AutoFeatureExtractor.from_pretrained(cfg["hf"])
            enc = Wav2Vec2Model.from_pretrained(cfg["hf"], torch_dtype=dtype).to(device).eval()
            picks = layer_picks(enc.config.num_hidden_layers)
            for g in ids:
                x = fe(load(g), sampling_rate=SR, return_tensors="pt").input_values.to(device, dtype)
                hs = enc(x, output_hidden_states=True).hidden_states
                h = pool2(torch.stack([hs[k][0] for k in picks], 1).float().cpu().numpy()).astype(np.float16)
                f.write(h.tobytes()); index[g] = [offset, h.shape[0]]; offset += h.shape[0]
        else:
            from transformers import WhisperFeatureExtractor, WhisperModel
            fe = WhisperFeatureExtractor.from_pretrained(cfg["hf"])
            full = WhisperModel.from_pretrained(cfg["hf"], torch_dtype=dtype)
            enc = full.get_encoder().to(device).eval(); del full; gc.collect()     # decoder not used
            picks = layer_picks(enc.config.encoder_layers)
            for i in range(0, len(ids), 8):
                chunk = ids[i:i + 8]; wavs = [load(g) for g in chunk]
                x = fe(wavs, sampling_rate=SR, return_tensors="pt").input_features.to(device, dtype)   # 30 s windows
                hs = enc(x, output_hidden_states=True).hidden_states
                H = torch.stack([hs[k] for k in picks], 2).float().cpu().numpy()
                for b, (g, w) in enumerate(zip(chunk, wavs)):
                    n = min(H.shape[1], max(2, int(math.ceil(len(w) / SR * 50))))
                    h = pool2(H[b, :n]).astype(np.float16)
                    f.write(h.tobytes()); index[g] = [offset, h.shape[0]]; offset += h.shape[0]
    json.dump(dict(index=index, frames=offset, dim=int(h.shape[-1]), picks=picks, hf=cfg["hf"]),
              open(f"{out_dir}/index.json", "w"))
    del enc; gc.collect(); torch.cuda.empty_cache()


def open_feats(feat_dir):
    meta = json.load(open(f"{feat_dir}/index.json"))
    X = np.memmap(f"{feat_dir}/feats.bin", dtype=np.float16, mode="r", shape=(meta["frames"], 3, meta["dim"]))
    return X, meta


class Feats(torch.utils.data.Dataset):
    def __init__(self, X, meta, ids, Y):
        self.X, self.ix, self.ids, self.Y = X, meta["index"], list(ids), Y

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        g = self.ids[i]; o, n = self.ix[g]
        return torch.from_numpy(np.asarray(self.X[o:o + n], dtype=np.float32)), torch.tensor(self.Y[g])


def collate(b):
    lens = torch.tensor([len(x) for x, _ in b]); _, L, Dm = b[0][0].shape
    Xb = torch.zeros(len(b), int(lens.max()), L, Dm)
    for i, (x, _) in enumerate(b):
        Xb[i, :len(x)] = x
    return Xb, lens, torch.stack([y for _, y in b])


# ----------------------------------------------------------------------------------------------- model
class SlotHeads(nn.Module):
    """learned mix of 3 layers -> layer norm -> slot attention -> 20 classifiers"""

    def __init__(self, slot_sizes, d, n_layers=3, drop=0.35):
        super().__init__()
        self.mix = nn.Parameter(torch.zeros(n_layers))
        self.ln = nn.LayerNorm(d)
        self.in_drop = nn.Dropout(0.1)
        self.queries = nn.Parameter(torch.randn(len(slot_sizes), d))
        self.key = nn.Linear(d, d)
        self.heads = nn.ModuleList([nn.Sequential(nn.Dropout(drop), nn.Linear(d, n)) for n in slot_sizes])

    def forward(self, x, lens):
        h = self.in_drop(self.ln((x * self.mix.softmax(0)[None, None, :, None]).sum(2)))
        return slot_attention(h, lens, self.queries, self.key, self.heads)


# ----------------------------------------------------------------------------------------------- training
@torch.no_grad()
def predict(model, ds, slots, device, bs=64):
    model.eval(); P, C, k = {}, {}, 0
    for X, lens, _ in torch.utils.data.DataLoader(ds, bs, shuffle=False, collate_fn=collate):
        probs = [o.softmax(-1) for o in model(X.to(device), lens.to(device))]
        top = torch.stack([p.argmax(-1) for p in probs], 1).cpu().numpy()
        conf = torch.stack([p.max(-1).values for p in probs], 1).cpu().numpy()
        for y, c in zip(top, conf):
            g = ds.ids[k]; P[g], C[g] = slots.decode(list(y)), float(c.min()); k += 1
    return P, C


def fit(model, X, meta, ids, Y, slots, truth, out_dir, device):
    tr, va = Feats(X, meta, ids["train"], Y), Feats(X, meta, ids["val"], Y)
    dl = torch.utils.data.DataLoader(tr, BATCH, shuffle=True, collate_fn=collate, num_workers=2, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps = EPOCHS * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / (WARMUP * len(dl))) *
                                               0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    ckpt, best_path = f"{out_dir}/last.pt", f"{out_dir}/best.pt"
    start, best, best_ep, hist = 0, -1, 0, []
    if os.path.exists(ckpt):                                     # resume
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, best_ep, hist = ck["epoch"] + 1, ck["best"], ck["best_ep"], ck["hist"]
    ce = nn.CrossEntropyLoss(ignore_index=IGN)
    for ep in range(start, EPOCHS):
        if ep >= MIN_EPOCHS and ep - best_ep >= PATIENCE:
            break
        model.train(); t0, tot = time.time(), 0.0
        for Xb, lens, y in dl:
            out = model(Xb.to(device), lens.to(device)); y = y.to(device)
            loss = sum(ce(o, y[:, k]) for k, o in enumerate(out) if (y[:, k] != IGN).any()) / len(out)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); sched.step()
            tot += loss.item()
        P, _ = predict(model, va, slots, device)
        s = scores(P, truth, va.ids); v = val_score(s)
        hist.append(dict(epoch=ep, loss=tot / len(dl), val=v, **s))
        if v > best:
            best, best_ep = v, ep; torch.save(model.state_dict(), best_path)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep,
                        best=best, best_ep=best_ep, hist=hist), ckpt)
        print(f"ep {ep:3d}  loss {tot / len(dl):.3f}  val {v:.3f}  all4 {s['all 4 commands right']:.2f}  "
              f"cs {s['callsign (when said)']:.2f}  exact {s['exact match (all 5)']:.2f}  "
              f"{'*' if best_ep == ep else ' '}  {time.time() - t0:.0f}s")
    model.load_state_dict(torch.load(best_path, map_location=device))
    pd.DataFrame(hist).to_csv(f"{out_dir}/history.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="data/clips")
    ap.add_argument("--labels", default="data/generated_script.csv")
    ap.add_argument("--out", required=True, help="results folder; one sub-folder per model")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(SEED); np.random.seed(SEED)

    D, S, truth = load_data(a.clips, a.labels)
    slots = Slots(truth)
    Y = {g: slots.encode(t) for g, t in truth.items()}
    ids = {s: D.id[D.split == s].tolist() for s in ("train", "val", "test")}

    for name in a.models:
        out_dir = os.path.join(a.out, f"{name}_frozen_heads"); os.makedirs(out_dir, exist_ok=True)
        feat_dir = os.path.join(out_dir, "features")
        extract(MODELS[name], D.id.tolist(), a.clips, feat_dir, device)
        X, meta = open_feats(feat_dir)
        torch.manual_seed(SEED)
        model = SlotHeads(slots.sizes, meta["dim"]).to(device)
        print(f"{name}: {sum(p.numel() for p in model.parameters()):,} trained parameters (encoder frozen)")
        fit(model, X, meta, ids, Y, slots, truth, out_dir, device)
        te = Feats(X, meta, ids["test"], Y)
        P, conf = predict(model, te, slots, device)
        R = save_test(P, conf, truth, S, te.ids, out_dir)
        torch.save(dict(heads=model.state_dict(), hf=meta["hf"], picks=meta["picks"], dim=meta["dim"],
                        SLOTS=slots.slots, AIRLINES=slots.airlines, FIX_VOCAB=slots.fixes, test_results=R),
                   f"{out_dir}/heads.pt")


if __name__ == "__main__":
    main()
