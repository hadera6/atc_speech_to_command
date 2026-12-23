"""Fine-tuned pre-trained ATC encoder (Whisper) + slot heads.

speech -> log-Mel -> Transformer encoder (fine-tuned; decoder not used) -> mix of 3 layers -> slot attention -> 20 slots -> command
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
HF_MODEL = "jlvdoorn/whisper-small-atcosim"
EPOCHS, MIN_EPOCHS, PATIENCE = 30, 5, 8
BATCH, ACCUM = 8, 4                                          # 8 clips x 4 steps = 32 per update
LR_ENC, LR_HEAD, WEIGHT_DECAY, WARMUP_EPOCHS = 1e-5, 1e-3, 1e-2, 1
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


# ----------------------------------------------------------------------------------------------- model
class FineTuned(nn.Module):
    """Whisper: log-Mel -> Transformer encoder (trained; decoder not used) -> slot heads"""

    def __init__(self, slot_sizes):
        super().__init__()
        from transformers import WhisperFeatureExtractor, WhisperModel
        full = WhisperModel.from_pretrained(HF_MODEL)
        self.enc = full.get_encoder(); del full
        self.enc.gradient_checkpointing_enable()
        self.fe = WhisperFeatureExtractor.from_pretrained(HF_MODEL)
        self.picks = layer_picks(self.enc.config.encoder_layers)
        d = self.enc.config.d_model
        self.mix = nn.Parameter(torch.zeros(len(self.picks)))
        self.ln, self.in_drop = nn.LayerNorm(d), nn.Dropout(0.1)
        self.queries = nn.Parameter(torch.randn(len(slot_sizes), d))
        self.key = nn.Linear(d, d)
        self.heads = nn.ModuleList([nn.Sequential(nn.Dropout(0.35), nn.Linear(d, n)) for n in slot_sizes])

    @staticmethod
    def spec_mask(x, lens):
        """SpecAugment on the real (unpadded) part of the log-Mel input"""
        x = x.clone()
        for b in range(x.shape[0]):
            T = int(min(3000, lens[b] // 160))
            for _ in range(2):
                f = random.randint(0, 8); f0 = random.randint(0, 80 - f); x[b, f0:f0 + f, :T] = x[b, :, :T].min()
                t = random.randint(0, max(1, min(40, T // 8))); t0 = random.randint(0, max(0, T - t))
                x[b, :, t0:t0 + t] = x[b, :, :T].min()
        return x

    def encode(self, W, lens):
        wavs = [w[:l].float().cpu().numpy() for w, l in zip(W, lens)]
        x = self.fe(wavs, sampling_rate=SR, return_tensors="pt").input_features.to(W.device)   # 30 s windows
        if self.training:
            x = self.spec_mask(x, lens)
        hs = self.enc(x, output_hidden_states=True).hidden_states
        return hs, torch.clamp(torch.ceil(lens.float() / SR * 50).long(), 2, hs[-1].shape[1])

    def forward(self, W, lens):
        hs, flen = self.encode(W, lens)
        h = torch.stack([hs[k] for k in self.picks], 2).float()                  # B, T, 3, D
        h = (h * self.mix.softmax(0)[None, None, :, None]).sum(2)
        T = h.shape[1] // 2 * 2                                                     # 50 -> 25 frames/s
        h = h[:, :T].reshape(h.shape[0], T // 2, 2, -1).mean(2)
        flen = (flen // 2).clamp(min=1, max=T // 2)
        return slot_attention(self.in_drop(self.ln(h)), flen, self.queries, self.key, self.heads)


# ----------------------------------------------------------------------------------------------- training
@torch.no_grad()
def predict(model, ids, audio, Y, slots, device, bs=16):
    model.eval(); P, C = {}, {}
    for i in range(0, len(ids), bs):
        chunk = ids[i:i + bs]
        W, lens, _ = collate([(torch.from_numpy(audio[g][: 30 * SR]), torch.tensor(Y[g])) for g in chunk])
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            out = model(W.to(device), lens.to(device))
        probs = [o.float().softmax(-1) for o in out]
        top = torch.stack([p.argmax(-1) for p in probs], 1).cpu().numpy()
        conf = torch.stack([p.max(-1).values for p in probs], 1).cpu().numpy()
        for g, y, c in zip(chunk, top, conf):
            P[g], C[g] = slots.decode(list(y)), float(c.min())
    return P, C


def fit(model, ids, audio, Y, slots, truth, out_dir, device):
    train_dl = torch.utils.data.DataLoader(Clips(ids["train"], audio, Y, True, 30 * SR), BATCH, shuffle=True,
                                           collate_fn=collate, num_workers=2, drop_last=True)
    enc_p = [p for n, p in model.named_parameters() if n.startswith("enc.") and p.requires_grad]
    head_p = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([dict(params=enc_p, lr=LR_ENC), dict(params=head_p, lr=LR_HEAD)], weight_decay=WEIGHT_DECAY)
    per_ep = math.ceil(len(train_dl) / ACCUM); total, warm = EPOCHS * per_ep, WARMUP_EPOCHS * per_ep
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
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
        model.train(); t0, tot = time.time(), 0.0; opt.zero_grad()
        for k, (W, lens, y) in enumerate(train_dl):
            y = y.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                out = model(W.to(device), lens.to(device))
            out = [o.float() for o in out]
            loss = sum(ce(o, y[:, j]) for j, o in enumerate(out) if (y[:, j] != IGN).any()) / len(out)
            scaler.scale(loss / ACCUM).backward(); tot += loss.item()
            if (k + 1) % ACCUM == 0 or k + 1 == len(train_dl):
                scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()
        P, _ = predict(model, ids["val"], audio, Y, slots, device)
        s = scores(P, truth, ids["val"]); v = val_score(s)
        hist.append(dict(epoch=ep, loss=tot / len(train_dl), val=v, **s))
        if v > best:
            best, best_ep = v, ep; torch.save(model.state_dict(), best_path)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep,
                        best=best, best_ep=best_ep, hist=hist), ckpt)
        print(f"ep {ep:3d}  loss {tot / len(train_dl):.3f}  val {v:.3f}  all4 {s['all 4 commands right']:.2f}  "
              f"cs {s['callsign (when said)']:.2f}  exact {s['exact match (all 5)']:.2f}  "
              f"{'*' if best_ep == ep else ' '}  {time.time() - t0:.0f}s")
    model.load_state_dict(torch.load(best_path, map_location=device))
    pd.DataFrame(hist).to_csv(f"{out_dir}/history.csv", index=False)


def main():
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

    model = FineTuned(slots.sizes).to(device)
    n_all = sum(p.numel() for p in model.parameters()); n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{n_all / 1e6:.1f} M parameters, {n_tr / 1e6:.1f} M trained")
    fit(model, ids, audio, Y, slots, truth, a.out, device)

    P, conf = predict(model, ids["test"], audio, Y, slots, device)
    R = save_test(P, conf, truth, S, ids["test"], a.out)
    torch.save(dict(model=model.state_dict(), hf=HF_MODEL, kind="whisper", picks=model.picks, SLOTS=slots.slots,
                    AIRLINES=slots.airlines, FIX_VOCAB=slots.fixes, test_results=R), f"{a.out}/whisper_finetuned.pt")


if __name__ == "__main__":
    main()
