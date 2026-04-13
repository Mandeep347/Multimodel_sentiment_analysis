"""
checkpoint_to_csv.py
====================
Converts checkpoint.jsonl into a properly ordered dataset CSV.

Just edit the CONFIG block below and press Run (F5) in VSCode.
"""

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                          ⚙️  CONFIGURATION                                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

CHECKPOINT_FILE = "checkpoint2.jsonl"            # Input checkpoint file
OUTPUT_CSV      = "bollywood_dataset_with_features.csv"   # Output CSV path
N_MFCC          = 13                            # Must match what was used during extraction

# ══════════════════════════════════════════════════════════════════════════════

import json
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def main():
    path = Path(CHECKPOINT_FILE)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {CHECKPOINT_FILE}")

    # ── Read all records from .jsonl ──────────────────────────────────────────
    records = []
    skipped = 0
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                log.warning("Line %d is malformed and will be skipped: %s", i, e)
                skipped += 1

    log.info("Records loaded: %d  |  Malformed lines skipped: %d", len(records), skipped)

    if not records:
        log.error("No valid records found in checkpoint — nothing to write.")
        return

    # ── Build DataFrame ───────────────────────────────────────────────────────
    df = pd.DataFrame(records)

    # ── Canonical column order ────────────────────────────────────────────────
    id_cols     = ["track_name", "track_artist", "lyrics", "audio_path"]
    mfcc_cols   = [f"mfcc_{i}"   for i in range(1, N_MFCC + 1)]
    chroma_cols = [f"chroma_{i}" for i in range(1, 13)]
    scalar_cols = ["spectral_centroid", "spectral_bandwidth", "zcr", "rms"]
    target_col  = ["valence"]

    ordered = id_cols + mfcc_cols + chroma_cols + scalar_cols + target_col
    ordered = [c for c in ordered if c in df.columns]       # only keep cols that exist
    extra   = [c for c in df.columns if c not in ordered]   # any unexpected extras

    df = df[ordered + extra]

    # ── Save ──────────────────────────────────────────────────────────────────
    df.to_csv(OUTPUT_CSV, index=False)
    log.info("✔ Saved: %s  (%d rows × %d columns)", OUTPUT_CSV, len(df), len(df.columns))
    log.info("Columns: %s", list(df.columns))


if __name__ == "__main__":
    main()