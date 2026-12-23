# ATC Speech-to-Command

Spoken air traffic control (ATC) instructions are turned directly into structured commands, for example

> *"lufthansa four five two climb flight level one two zero proceed direct tenlo"*
> → `CS LUFTHANSA 452  ALT 12000  DCT TENLO`

Two models trained from scratch (TinyCRNN, Conformer) are compared with two families of pre-trained, ATC-tuned speech models (wav2vec 2.0, Whisper), all evaluated on the same data and the same test set.

---

## 1. Pipeline at a glance

```
ATC templates (ATCOSIM, UWB-ATCC)
        │  fill with airlines, navigation points, values
        ▼
Script: 3,000 instructions (spoken text + command label)
        │  read aloud by 3 speakers
        ▼
Audio clips (one instruction per clip)
        │  split into training / validation / test
        ▼
Training / validation / test
        │
        ▼
Models: speech → 20 output slots → command
        │
        ▼
Evaluation on the same unseen test clips
```

---

## 2. Data

### 2.1 How the instructions were generated

1. **Templates from real controller speech.** Command patterns were extracted from two public ATC corpora, **ATCOSIM** and **UWB-ATCC** — 580 templates such as `<CALLSIGN> climb flight level <FL> proceed direct <FIX>`.
2. **Vocabulary for the Nürnberg area.**
   - **40 airlines** that operate at Nürnberg, each with its official ICAO radiotelephony callsign (e.g. Lufthansa → LUFTHANSA, British Airways → SPEEDBIRD).
   - **60 navigation points**: the 50 nearest fixes within 150 km of Nürnberg airport plus 10 VORs.
3. **Slot filling.** Each template is filled with a randomly chosen airline and flight number (or a registration), navigation point and command values (headings, flight levels / altitudes, speeds), using ICAO number words (e.g. "niner").
4. **Result: 3,000 instructions**, each with its spoken text and its command label.

### 2.2 Label format

```
CS <callsign>   HDG <heading>   ALT <altitude>   SPD <speed>   DCT <fix>
```

Only the commands that are spoken appear, e.g. `CS EASY 908  HDG L044  SPD 200`.

### 2.3 Command distribution (3,000 instructions)

| Command | Callsign | Heading | Altitude | Speed | Direct-to |
|---|---|---|---|---|---|
| Share of instructions | 90 % | 34 % | 39 % | 32 % | 35 % |

| Commands per instruction | 1 | 2 | 3 |
|---|---|---|---|
| Share | 66 % | 29 % | 5 % |

### 2.4 Recordings and split

- The 3,000 instructions were read aloud by **3 speakers**, giving **2,975 usable clips**, one instruction per clip.
- The clips are split into training, validation and test:

| Split | Share | Clips |
|---|---|---|
| Training | 80 % | 2,378 |
| Validation | 10 % | 299 |
| Test | 10 % | 298 |

**Split method:** not random. The clips are kept in 120 groups of 25, in the order they were recorded:
- groups 10, 20, 30, … → test (12 groups)
- groups 5, 15, 25, … → validation (12 groups)
- all other groups → training (96 groups)

---

## 3. Models

All models share the same **output**: **20 slots**, each a small classifier, which together form the command.

| Field (slots) | Slots |
|---|---|
| Callsign (7) | airline (1) + characters (6: digit / letter / end) |
| Heading (4) | type (1: none / plain / left / right) + digits (3) |
| Altitude (4) | present (1: yes / no) + digits (3, hundreds of feet) |
| Speed (4) | type (1: none / knots / Mach) + digits (3) |
| Direct-to (1) | fix (1: one of the 60 navigation points or none) |
| **Total** | **7 + 4 + 4 + 4 + 1 = 20** |

A **slot-attention** layer gives each slot its own learned query, which looks over the whole utterance and picks the part relevant to that slot. So every model maps **speech directly to a command**, without an intermediate transcript or a text parser.

### 3.1 Tiny Convolutional Recurrent Neural Network (TinyCRNN) — from scratch, 0.4 M parameters

A small network that first finds local sound patterns with convolutions and then reads the sequence in both directions with a recurrent layer.

- **Input:** 40-band log-Mel spectrogram
- **Convolutional front-end:** 3 CNN blocks (two 3×3 convolutions + batch norm + ReLU + max-pooling each; 16 → 32 → 64 channels)
- **Recurrent layer:** 1-layer **bidirectional GRU** (Gated Recurrent Unit), reading the utterance forwards and backwards
- **Output:** slot attention → 20 classifiers

### 3.2 Conformer (Convolution-augmented Transformer) — from scratch, 1.7 M parameters

A Transformer encoder whose blocks also contain a convolution module, combining global context (self-attention) with local sound patterns (convolution).

- **Input:** 40-band log-Mel spectrogram
- **Subsampling:** 2 strided convolutions (time ÷ 4)
- **Encoder:** 6 Conformer blocks, each:
  ½ feed-forward → multi-head self-attention → convolution module (pointwise conv + GLU, depthwise conv, batch norm, Swish) → ½ feed-forward → layer norm
- **Output:** slot attention → 20 classifiers

### 3.3 wav2vec 2.0 (XLS-R, ATC-tuned) — pre-trained, ≈317 M parameters

`Jzuluaga/wav2vec2-xls-r-300m-en-atc-uwb-atcc-and-atcosim` (Idiap + DLR).
A self-supervised speech model: pre-trained on large amounts of unlabelled speech by predicting masked parts of the audio, then fine-tuned by its authors to transcribe ATC speech (UWB-ATCC + ATCOSIM).

- **Input:** raw waveform
- **Feature encoder:** 7-layer CNN
- **Context network:** 24-layer Transformer encoder
- **Our output:** its text layer is replaced by slot attention → 20 classifiers

### 3.4 Whisper (ATC-tuned) — pre-trained encoder

ATC-tuned Whisper models from TU Delft (Whisper-ATC, van Doorn et al.).
An encoder-decoder speech model trained with supervision on ≈680,000 h of transcribed speech, then fine-tuned by its authors on ATC speech.

- **Input:** 80-band log-Mel spectrogram
- **Encoder:** 2 convolutions + Transformer encoder
- **Decoder:** not used
- **Our output:** slot attention → 20 classifiers

### 3.5 How the pre-trained models are used

| Setting | What is trained on our data |
|---|---|
| **Frozen encoder + heads** | only the slot heads; the encoder stays as published (wav2vec 2.0, Whisper) |
| **Fine-tuned** | encoder **and** slot heads (wav2vec 2.0, Whisper) |

---

## 4. Evaluation

All scores are computed on the same 298 test clips, never used in training.

| Score | Meaning |
|---|---|
| **All correct** | every field of the instruction (callsign + all commands, including "not said") is exactly right |
| **All 4 commands correct** | heading, altitude, speed and direct-to all exactly right (callsign ignored) |
| **Per command** (callsign, heading, …) | of the clips where that command was said, the share recognised exactly |

---

## 5. Results

| | TinyCRNN | Conformer | wav2vec 2.0 frozen | Whisper frozen | wav2vec 2.0 fine-tuned | Whisper fine-tuned |
|---|---|---|---|---|---|---|
| Parameters | 0.4 M | 1.7 M | 317 M (1.5 M trained) | 640 M (1.9 M trained) | 317 M | 89 M |
| **All correct** | 51 % | 64 % | 29 % | 49 % | 69 % | **76 %** |
| All 4 commands correct | 74 % | 80 % | 75 % | 77 % | 88 % | **88 %** |
| Callsign | 64 % | 74 % | 33 % | 57 % | 71 % | **80 %** |
| Heading | 77 % | 81 % | 75 % | 77 % | **89 %** | **89 %** |
| Altitude | 86 % | **93 %** | 90 % | 84 % | **93 %** | **93 %** |
| Speed | 86 % | **95 %** | 85 % | 84 % | 93 % | **95 %** |
| Direct-to | 73 % | 71 % | 79 % | 83 % | 89 % | **90 %** |

All results are on the same 298 test clips, never used in training.

**Main findings**

- The **Conformer** is the best model trained from scratch and clearly beats the TinyCRNN (64 % vs 51 % all correct).
- **Frozen** pre-trained encoders with only new heads do **not** beat the Conformer: they fail mainly on callsigns, which they cannot adapt to, but they beat the from-scratch models on direct-to (fix names).
- **Fine-tuning** lets the pre-trained encoder adapt to our data and gives the best results.
- **Whisper fine-tuned** is the best model overall: **76 % all correct**, 88 % all 4 commands and 80 % callsign — with 89 M parameters, about a quarter of wav2vec 2.0. It is best or equal-best on every field.
- **wav2vec 2.0 fine-tuned** comes second (69 % all correct, 88 % all 4 commands); it matches Whisper on the commands but is weaker on callsigns (71 %).
- Without the misaligned test clips (see below), Whisper fine-tuned reaches **84 % all correct**.

---

## 6. Known issues and next steps

- **Misaligned recordings.** In one part of the data (about 500 clips) some clips carry the label of a neighbouring instruction and a few clips are missing. This costs every model about 10 points in "all correct"; without these clips the Conformer reaches ≈74 %. Fixing them is the single biggest improvement.
- **Callsign formats.** Callsigns with letters (e.g. `4962WT`) and registrations are rare in the data (≈19 % and ≈7 %) compared with real traffic, and are the most common error. More such lines should be generated and recorded.
- **New speakers.** All models are trained on 3 voices; for speakers outside the training data, more voices (and possibly public ATC recordings) are needed.
