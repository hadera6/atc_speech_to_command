"""Collect test_results.csv of every model into one comparison table."""
import argparse
import glob
import os

import pandas as pd

ROWS = {"exact match (all 5)": "All correct", "all 4 commands right": "All 4 commands correct",
        "callsign (when said)": "Callsign", "heading (when said)": "Heading", "altitude (when said)": "Altitude",
        "speed (when said)": "Speed", "direct_to (when said)": "Direct-to", "clips": "test clips"}
ORDER = ["tiny_crnn", "conformer", "wav2vec2_frozen_heads", "whisper_frozen_heads", "wav2vec2_finetuned", "whisper_finetuned"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    found = {os.path.basename(os.path.dirname(p)): p for p in glob.glob(os.path.join(a.results, "*", "test_results.csv"))}
    cols = {m: pd.read_csv(found[m], index_col=0).iloc[:, 0].reindex(list(ROWS)) for m in ORDER if m in found}
    T = pd.DataFrame(cols).rename(index=ROWS)
    T.to_csv(os.path.join(a.results, "compare_all.csv"))
    print(T.round(3).to_string())
