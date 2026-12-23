"""Conformer (convolution-augmented Transformer) with slot attention, trained from scratch.

speech -> 40-band log-Mel -> conv subsampling -> 6 Conformer blocks -> slot attention -> 20 slots -> command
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
import torch.nn.functional as F

# ----------------------------------------------------------------------------------------------- settings
EPOCHS, MIN_EPOCHS, PATIENCE = 200, 60, 40
BATCH, LR, WEIGHT_DECAY, WARMUP = 32, 1e-3, 1e-2, 10
NO_AUG_EPOCHS = 10                       # plain clips first, then augmentation
D_MODEL, N_BLOCKS, N_HEADS, FF_MULT, CONV_KERNEL, DROPOUT = 112, 6, 4, 3, 15, 0.1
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


# ----------------------------------------------------------------------------------------------- augmentation
from scipy.signal import butter, resample, sosfilt

RADIO = butter(4, [300, 3400], btype="band", fs=SR, output="sos")


def augment(y, rng):
    """speed, room echo, radio band, noise, gain"""
    if rng.random() < 0.8:
        f = rng.uniform(0.8, 1.3); y = resample(y, max(1600, int(len(y) / f))).astype(np.float32)
    if rng.random() < 0.3:
        ir = np.zeros(int(SR * rng.uniform(0.05, 0.3)), np.float32); ir[0] = 1
        ir[1:] = rng.standard_normal(len(ir) - 1) * np.exp(-np.linspace(0, 8, len(ir) - 1)) * 0.3
        y = np.convolve(y, ir)[:len(y)].astype(np.float32)
    if rng.random() < 0.25:
        y = sosfilt(RADIO, y).astype(np.float32)
    if rng.random() < 0.7:
        snr = rng.uniform(5, 30); p = np.mean(y ** 2) + 1e-9
        y = y + rng.standard_normal(len(y)).astype(np.float32) * np.sqrt(p / 10 ** (snr / 10))
    return (y * rng.uniform(0.5, 1.5)).astype(np.float32)


class Clips(torch.utils.data.Dataset):
    def __init__(self, ids, audio, Y, train, max_len=None):
        self.ids, self.audio, self.Y, self.train, self.max_len = list(ids), audio, Y, train, max_len

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        g = self.ids[i]; y = self.audio[g]
        if self.train:
            y = augment(y, np.random.default_rng())
        if self.max_len:
            y = y[:self.max_len]
        return torch.from_numpy(np.ascontiguousarray(y)), torch.tensor(self.Y[g])


def collate(b):
    lens = torch.tensor([len(w) for w, _ in b]); W = torch.zeros(len(b), int(lens.max()))
    for i, (w, _) in enumerate(b):
        W[i, :len(w)] = w
    return W, lens, torch.stack([y for _, y in b])


# ----------------------------------------------------------------------------------------------- features
N_MELS = 40


class LogMel:
    """40-band log-Mel, normalised per clip (same as speech_to_command/tiny_crnn.py)"""

    def __init__(self, device):
        self.fb = torch.tensor(librosa.filters.mel(sr=SR, n_fft=400, n_mels=N_MELS, fmin=20, fmax=7600)).to(device)
        self.win = torch.hann_window(400).to(device)

    def __call__(self, wav, lens):
        spec = torch.stft(wav, n_fft=400, hop_length=160, win_length=400, window=self.win, center=True,
                          return_complex=True).abs() ** 2
        x = torch.log(torch.matmul(self.fb, spec) + 1e-6)
        T = x.shape[-1]; flen = (lens // 160 + 1).clamp(max=T)
        m = (torch.arange(T, device=x.device)[None] < flen[:, None])[:, None, :].float()
        mean = (x * m).sum(-1, keepdim=True) / m.sum(-1, keepdim=True)
        std = (((x - mean) ** 2 * m).sum(-1, keepdim=True) / m.sum(-1, keepdim=True)).sqrt() + 1e-5
        return (x - mean) / std * m, flen


def spec_augment(x):
    B, Fq, T = x.shape
    for b in range(B):
        for _ in range(2):
            f = random.randint(0, 6); f0 = random.randint(0, Fq - f); x[b, f0:f0 + f] = 0
            t = random.randint(0, min(20, T // 8)); t0 = random.randint(0, max(0, T - t)); x[b, :, t0:t0 + t] = 0
    return x


def slot_attention(h, valid_len, queries, key, heads):
    """one learned query per slot looks over the utterance -> one classifier per slot"""
    T = h.shape[1]
    pad = torch.arange(T, device=h.device)[None] >= valid_len.to(h.device)[:, None]
    s = torch.einsum("btd,sd->bst", key(h), queries) / math.sqrt(h.shape[-1])
    att = s.masked_fill(pad[:, None, :], -1e4).softmax(-1)
    ctx = torch.einsum("bst,btd->bsd", att, h)
    return [head(ctx[:, i]) for i, head in enumerate(heads)]


# ----------------------------------------------------------------------------------------------- model
class FeedForward(nn.Module):
    def __init__(self, d, mult, drop):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * mult), nn.SiLU(), nn.Dropout(drop),
                                 nn.Linear(d * mult, d), nn.Dropout(drop))

    def forward(self, x):
        return self.net(x)


class ConvModule(nn.Module):
    """layer norm -> pointwise conv + GLU -> depthwise conv -> batch norm -> Swish -> pointwise conv"""

    def __init__(self, d, k, drop):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.pw1 = nn.Conv1d(d, 2 * d, 1)
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.bn = nn.BatchNorm1d(d)
        self.pw2 = nn.Conv1d(d, d, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x, pad):
        y = self.ln(x).masked_fill(pad[..., None], 0).transpose(1, 2)
        y = F.glu(self.pw1(y), dim=1)
        y = F.silu(self.bn(self.dw(y)))
        return self.drop(self.pw2(y).transpose(1, 2))


class ConformerBlock(nn.Module):
    """1/2 feed-forward -> self-attention -> convolution module -> 1/2 feed-forward -> layer norm"""

    def __init__(self, d, heads, mult, k, drop):
        super().__init__()
        self.ff1, self.ff2 = FeedForward(d, mult, drop), FeedForward(d, mult, drop)
        self.ln_att = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.conv = ConvModule(d, k, drop)
        self.ln_out = nn.LayerNorm(d)

    def forward(self, x, pad):
        x = x + 0.5 * self.ff1(x)
        y = self.ln_att(x)
        x = x + self.drop(self.att(y, y, y, key_padding_mask=pad, need_weights=False)[0])
        x = x + self.conv(x, pad)
        x = x + 0.5 * self.ff2(x)
        return self.ln_out(x)


def sinusoid(T, d, device):
    pos = torch.arange(T, device=device)[:, None]; i = torch.arange(0, d, 2, device=device)
    ang = pos / (10000 ** (i / d)); pe = torch.zeros(T, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(ang), torch.cos(ang)
    return pe


class ConformerSlots(nn.Module):
    """conv subsampling (time / 4) -> Conformer blocks -> slot attention"""

    def __init__(self, slot_sizes, d=D_MODEL, blocks=N_BLOCKS, heads=N_HEADS, mult=FF_MULT, k=CONV_KERNEL, drop=DROPOUT):
        super().__init__()
        self.sub = nn.Sequential(nn.Conv2d(1, d, 3, stride=2, padding=1), nn.ReLU(),
                                 nn.Conv2d(d, d, 3, stride=2, padding=1), nn.ReLU())
        self.sub_proj = nn.Linear(d * ((N_MELS + 3) // 4), d)
        self.in_drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([ConformerBlock(d, heads, mult, k, drop) for _ in range(blocks)])
        self.queries = nn.Parameter(torch.randn(len(slot_sizes), d))
        self.key = nn.Linear(d, d)
        self.heads = nn.ModuleList([nn.Sequential(nn.Dropout(0.35), nn.Linear(d, n)) for n in slot_sizes])

    def forward(self, x, flen):
        h = self.sub(x.unsqueeze(1)); B, C, Fq, T = h.shape
        h = self.sub_proj(h.permute(0, 3, 1, 2).reshape(B, T, C * Fq))
        h = self.in_drop(F.layer_norm(h, h.shape[-1:]) + sinusoid(T, h.shape[-1], h.device))
        hl = ((((flen - 1) // 2 + 1) - 1) // 2 + 1).clamp(min=1, max=T)
        pad = torch.arange(T, device=h.device)[None] >= hl.to(h.device)[:, None]
        for blk in self.blocks:
            h = blk(h, pad)
        return slot_attention(h, hl, self.queries, self.key, self.heads)


def build(slot_sizes):
    return ConformerSlots(slot_sizes)


# ----------------------------------------------------------------------------------------------- training
def predict(model, feats, ids, audio, Y, slots, device, bs=64):
    model.eval(); P, C = {}, {}
    with torch.no_grad():
        for i in range(0, len(ids), bs):
            chunk = ids[i:i + bs]
            W, lens, _ = collate([(torch.from_numpy(audio[g]), torch.tensor(Y[g])) for g in chunk])
            x, flen = feats(W.to(device), lens.to(device))
            probs = [o.softmax(-1) for o in model(x, flen)]
            top = torch.stack([p.argmax(-1) for p in probs], 1).cpu().numpy()
            conf = torch.stack([p.max(-1).values for p in probs], 1).cpu().numpy()
            for g, y, c in zip(chunk, top, conf):
                P[g], C[g] = slots.decode(list(y)), float(c.min())
    return P, C


def fit(model, feats, ids, audio, Y, slots, truth, out_dir, device):
    train_dl = torch.utils.data.DataLoader(Clips(ids["train"], audio, Y, True), BATCH, shuffle=True,
                                           collate_fn=collate, num_workers=2, drop_last=True)
    plain_dl = torch.utils.data.DataLoader(Clips(ids["train"], audio, Y, False), BATCH, shuffle=True,
                                           collate_fn=collate, num_workers=2, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps = EPOCHS * len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / (WARMUP * len(train_dl))) *
                                               0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    ckpt, best_path = f"{out_dir}/last.pt", f"{out_dir}/best.pt"
    start, best, best_ep, hist = 0, -1, 0, []
    if os.path.exists(ckpt):                                     # resume
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, best_ep, hist = ck["epoch"] + 1, ck["best"], ck["best_ep"], ck["hist"]
    ce = nn.CrossEntropyLoss(ignore_index=IGN)
    for ep in range(start, EPOCHS):
        model.train(); t0, tot = time.time(), 0.0
        aug = ep >= NO_AUG_EPOCHS
        for W, lens, y in (train_dl if aug else plain_dl):
            x, flen = feats(W.to(device), lens.to(device)); y = y.to(device)
            if aug:
                x = spec_augment(x)
            out = model(x, flen)
            loss = sum(ce(o, y[:, k]) for k, o in enumerate(out) if (y[:, k] != IGN).any()) / len(out)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); sched.step()
            tot += loss.item()
        P, _ = predict(model, feats, ids["val"], audio, Y, slots, device)
        s = scores(P, truth, ids["val"]); v = val_score(s)
        hist.append(dict(epoch=ep, loss=tot / len(train_dl), val=v, **s))
        if v > best:
            best, best_ep = v, ep; torch.save(model.state_dict(), best_path)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep,
                        best=best, best_ep=best_ep, hist=hist), ckpt)
        print(f"ep {ep:3d}  loss {tot / len(train_dl):.3f}  val {v:.3f}  all4 {s['all 4 commands right']:.2f}  "
              f"cs {s['callsign (when said)']:.2f}  exact {s['exact match (all 5)']:.2f}  "
              f"{'*' if best_ep == ep else ' '}  {time.time() - t0:.0f}s")
        if ep >= MIN_EPOCHS and ep - best_ep >= PATIENCE:
            break
    model.load_state_dict(torch.load(best_path, map_location=device))
    pd.DataFrame(hist).to_csv(f"{out_dir}/history.csv", index=False)


def main(build_model, arch, model_file):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="data/clips")
    ap.add_argument("--labels", default="data/generated_script.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

    D, S, truth = load_data(a.clips, a.labels)
    slots = Slots(truth)
    Y = {g: slots.encode(t) for g, t in truth.items()}
    ids = {s: D.id[D.split == s].tolist() for s in ("train", "val", "test")}
    audio = load_audio(D.id, a.clips)
    print({s: len(v) for s, v in ids.items()})

    feats = LogMel(device)
    model = build_model(slots.sizes).to(device)
    print(f"{arch}: {sum(p.numel() for p in model.parameters()):,} parameters")
    fit(model, feats, ids, audio, Y, slots, truth, a.out, device)

    P, conf = predict(model, feats, ids["test"], audio, Y, slots, device)
    R = save_test(P, conf, truth, S, ids["test"], a.out)
    torch.save(dict(model=model.state_dict(), arch=arch, size=dict(d=D_MODEL, blocks=N_BLOCKS, heads=N_HEADS,
                    ff_mult=FF_MULT, kernel=CONV_KERNEL), SLOTS=slots.slots, AIRLINES=slots.airlines,
                    FIX_VOCAB=slots.fixes, test_results=R), f"{a.out}/{model_file}")


if __name__ == "__main__":
    main(build, "ConformerSlots", "conformer.pt")
