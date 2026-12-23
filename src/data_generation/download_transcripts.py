"""Download the ATCOSIM and UWB-ATCC transcripts (text only, no audio) from Hugging Face."""
import argparse
import csv
import os

import pandas as pd

REPOS = {"atcosim": "Jzuluaga/atcosim_corpus", "uwb_atcc": "Jzuluaga/uwb_atcc"}
TEXT_COLS = ("text", "transcription", "sentence", "transcript")
ID_COLS = ("id", "filename", "audio_id", "segment_id")


def _pick(names, wanted):
    return next((c for c in wanted if c in names), None)


def transcripts_from_hf(repo):
    """all utterances of a dataset -> (table id / split / transcription, expected row count)"""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files
    files, rev = [], None
    for rev in ("main", "refs/convert/parquet"):
        files = sorted(f for f in list_repo_files(repo, repo_type="dataset", revision=rev) if f.endswith(".parquet"))
        if files:
            break
    if not files:
        raise RuntimeError(f"no parquet files in {repo}")
    parts, expected = [], 0
    for f in files:
        p = hf_hub_download(repo, f, repo_type="dataset", revision=rev)
        meta = pq.ParquetFile(p)
        expected += meta.metadata.num_rows
        names = meta.schema_arrow.names
        tcol, icol = _pick(names, TEXT_COLS), _pick(names, ID_COLS)
        if tcol is None:
            raise KeyError(f"no text column in {f}; columns are {names}")
        t = pq.read_table(p, columns=[c for c in (icol, tcol) if c]).to_pandas()
        split = "test" if "test" in f.lower() else "validation" if "valid" in f.lower() else "train"
        parts.append(pd.DataFrame({"id": t[icol].astype(str) if icol else [f"{f}#{i}" for i in range(len(t))],
                                   "split": split, "transcription": t[tcol]}))
    return pd.concat(parts, ignore_index=True), expected


def save_exact(df, expected, out):
    """save and check that nothing was lost or changed"""
    assert len(df) == expected, f"rows read {len(df)} != rows in dataset {expected}"
    assert df["transcription"].notna().all(), "missing transcription values"
    df.to_csv(out, index=False, quoting=csv.QUOTE_ALL, encoding="utf-8", lineterminator="\n")
    back = pd.read_csv(out, dtype=str, keep_default_na=False, encoding="utf-8")
    assert len(back) == len(df) and (back["transcription"].values == df["transcription"].astype(str).values).all()
    print(f"{out}: {len(df)} utterances")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/transcripts")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, repo in REPOS.items():
        save_exact(*transcripts_from_hf(repo), os.path.join(a.out, f"{name}_transcripts.csv"))
