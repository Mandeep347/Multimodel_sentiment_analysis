"""
prepare_dataset.py
==================
Downloads 30-second highlight clips for each song in a Spotify CSV using
yt-dlp, extracts librosa audio features, and writes a merged dataset CSV.

Just edit the CONFIG block below and press Run (F5) in VSCode.

Dependencies:
    pip install yt-dlp librosa numpy pandas tqdm
    ffmpeg must be on PATH (required by yt-dlp for audio conversion)
"""

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                          ⚙️  CONFIGURATION                                  ║
# ║  Edit these values — nothing below this block needs to be touched.          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# ── Paths ─────────────────────────────────────────────────────────────────────
INPUT_CSV       = "bollywood_human_ann.csv"           # Your input Spotify CSV
CLIPS_DIR       = "clips2"                       # Folder that contains / will contain clips
OUTPUT_CSV      = "bollywood_dataset_with_features.csv"   # Final output CSV
CHECKPOINT_FILE = "checkpoint2.jsonl"            # Auto-created; lets the script resume if interrupted

# ── Audio / feature settings ──────────────────────────────────────────────────
N_MFCC          = 13        # MFCC coefficients  (13 = standard; 20 = more detail)
CLIP_SECONDS    = 30        # Length of the energetic highlight window (seconds)
SAMPLE_RATE     = 22050     # Sample rate used by librosa
HOP_LENGTH      = 512       # Hop length used by librosa

# ── Runtime settings ──────────────────────────────────────────────────────────
WORKERS         = 4         # Parallel download threads (keep 2–6 to avoid YouTube rate-limits)
LIMIT           = None      # Int → process only first N rows for testing; None → all rows

# ══════════════════════════════════════════════════════════════════════════════
#  Nothing below this line needs to be edited.
# ══════════════════════════════════════════════════════════════════════════════

import json
import logging
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

# ─────────────────────────────── logging ─────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─────────────────────────────── filename helpers ────────────────────────────

def sanitize(text: str) -> str:
    """Remove filesystem-unsafe characters and collapse whitespace to underscores."""
    text = re.sub(r'[\\/*?:"<>|]', "", text)
    text = re.sub(r"\s+", "_", text.strip())
    return text[:120]


def find_existing_clip(clips_dir: Path, track_name: str, track_artist: str) -> Path | None:
    """
    Search *clips_dir* for an already-downloaded clip that matches this track.

    Existing clips follow the naming convention:
        {track_artist}_{track_name}_{any extra words}.mp3

    Matching rules
    ──────────────
    • Case-insensitive.
    • The file STEM must equal  artist_track  OR start with  artist_track_
      (the underscore separator guards against partial prefix matches).
    • File must be non-empty.
    """
    artist_s = sanitize(track_artist).lower()
    track_s  = sanitize(track_name).lower()
    prefix   = f"{artist_s}_{track_s}"

    for f in clips_dir.iterdir():
        if not f.is_file():
            continue
        stem_lower = f.stem.lower()          # filename without extension, lowercased
        if stem_lower == prefix or stem_lower.startswith(prefix + "_"):
            if f.stat().st_size > 0:
                log.info("  ✔ Existing clip: %s", f.name)
                return f

    return None


def new_clip_path(clips_dir: Path, track_name: str, track_artist: str) -> Path:
    """Return the path where a freshly downloaded clip will be saved."""
    stem = f"{sanitize(track_artist)}_{sanitize(track_name)}"
    return clips_dir / f"{stem}.mp3"


def primary_artist(track_artist: str) -> str:
    """
    Extract the first/primary artist from a field that may contain multiple
    artists separated by |, &, ,, / or ' ft.' / ' feat.' / ' x '.

    Examples
    ────────
    'Kishore Kumar|Lata Mangeshkar'  →  'Kishore Kumar'
    'A.R. Rahman & Shreya Ghoshal'   →  'A.R. Rahman'
    'Arijit Singh ft. Sunidhi'       →  'Arijit Singh'
    """
    # Split on common multi-artist separators
    artist = re.split(r'[|&,/]|\bft\.?\b|\bfeat\.?\b|\bx\b', track_artist, flags=re.IGNORECASE)[0]
    return artist.strip()


# ─────────────────────────────── highlight finder ────────────────────────────

def find_highlight(mp3_path: str) -> tuple[float, float]:
    """Return (start_sec, end_sec) for the most energetic CLIP_SECONDS window."""
    # Load into memory first so the file handle is released before we try to delete
    y, sr         = librosa.load(mp3_path, sr=SAMPLE_RATE, mono=True)
    rms           = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)[0]
    onset_str     = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP_LENGTH)

    def norm(x):
        rng = x.max() - x.min()
        return (x - x.min()) / rng if rng > 0 else x

    score         = norm(rms) + norm(onset_str)
    fps           = SAMPLE_RATE / HOP_LENGTH
    window_frames = int(CLIP_SECONDS * fps)
    duration      = librosa.get_duration(y=y, sr=sr)

    if window_frames >= len(score):
        return 0.0, duration

    window_sum = np.convolve(score, np.ones(window_frames), mode="valid")
    best_frame = int(np.argmax(window_sum))
    start_sec  = best_frame / fps
    end_sec    = min(start_sec + CLIP_SECONDS, duration)
    start_sec  = max(0.0, end_sec - CLIP_SECONDS)
    return start_sec, end_sec


# ─────────────────────────────── download helpers ────────────────────────────

def ffmpeg_trim(src: str, dst: str, start: float, end: float) -> None:
    """Trim *src* to [start, end] seconds and write to *dst* as MP3."""
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", src,
        "-ss", str(start),
        "-t",  str(end - start),
        "-c:a", "libmp3lame", "-q:a", "5",
        dst,
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def primary_artist(track_artist: str) -> str:
    """
    Extract the first/primary artist from a field that may contain multiple
    artists separated by |, &, ,, / or ' ft.' / ' feat.' / ' x '.

    Examples
    ────────
    'Kishore Kumar|Lata Mangeshkar'  →  'Kishore Kumar'
    'A.R. Rahman & Shreya Ghoshal'   →  'A.R. Rahman'
    'Arijit Singh ft. Sunidhi'       →  'Arijit Singh'
    """
    artist = re.split(r'[|&,/]|\bft\.?\b|\bfeat\.?\b|\bx\b', track_artist, flags=re.IGNORECASE)[0]
    return artist.strip()


def download_clip(track_name: str, track_artist: str, clips_dir: Path, retries: int = 2) -> Path | None:
    """
    Search YouTube for the track, download audio, trim to the energetic
    highlight window, and save as MP3.  Returns the Path or None on failure.
    """
    # Use only the primary artist for the search query — multi-artist fields like
    # "Kishore Kumar|Lata Mangeshkar" cause malformed queries that time out.
    search_artist = primary_artist(track_artist)
    query         = f"ytsearch1:{search_artist} {track_name} official audio"

    out_path     = new_clip_path(clips_dir, track_name, track_artist)
    tmp_stem     = f"_tmp_{sanitize(track_artist)}_{sanitize(track_name)}"
    tmp_template = str(clips_dir / f"{tmp_stem}.%(ext)s")

    yt_cmd = [
        "yt-dlp",
        "--quiet", "--no-warnings",
        "--format", "bestaudio/best",
        "--extract-audio", "--audio-format", "mp3", "--audio-quality", "5",
        "--output", tmp_template,
        "--no-playlist",
        "--socket-timeout", "30",
        query,
    ]

    for attempt in range(1, retries + 2):
        try:
            result = subprocess.run(yt_cmd, capture_output=True, text=True, timeout=120)
            if result.returncode != 0:
                raise RuntimeError(f"yt-dlp exit {result.returncode}: {result.stderr[:200]}")
            break
        except Exception as exc:
            if attempt <= retries:
                wait = 2 ** attempt
                log.warning("  Attempt %d failed (%s). Retrying in %ds...", attempt, exc, wait)
                time.sleep(wait)
            else:
                log.error("  Gave up after %d attempts: %s – %s", attempt, track_artist, track_name)
                return None

    tmp_files = sorted(clips_dir.glob(f"{tmp_stem}.*"))
    if not tmp_files:
        log.error("  Temp file not found after download: %s – %s", track_artist, track_name)
        return None
    tmp_file = tmp_files[0]

    try:
        start, end = find_highlight(str(tmp_file))
        # find_highlight loads audio into memory fully, so the file handle
        # is released before we reach ffmpeg_trim and unlink — safe on Windows.
        ffmpeg_trim(str(tmp_file), str(out_path), start, end)
        log.info("  ✔ Saved: %s  (%.1fs → %.1fs)", out_path.name, start, end)
        return out_path
    except Exception as exc:
        log.error("  Trim failed for %s – %s: %s", track_artist, track_name, exc)
        return None
    finally:
        # Windows-safe delete: retry briefly if the OS still holds the file lock
        for _ in range(5):
            try:
                tmp_file.unlink(missing_ok=True)
                break
            except PermissionError:
                time.sleep(0.5)


# ─────────────────────────────── feature extraction ──────────────────────────

def extract_features(audio_path: str) -> dict:
    """
    Load a clip and return a flat dict of mean audio features.

    Columns produced
    ────────────────
    mfcc_1 … mfcc_{N_MFCC}   Mel-frequency cepstral coefficients
    chroma_1 … chroma_12      Chroma (pitch-class) energy
    spectral_centroid         Brightness of the sound
    spectral_bandwidth        Width of the spectral distribution
    zcr                       Zero-crossing rate (noisiness / percussiveness)
    rms                       Root-mean-square energy (loudness)
    """
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    hop   = HOP_LENGTH

    mfcc   = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, hop_length=hop)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=hop)
    sc     = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop)[0].mean()
    sb     = librosa.feature.spectral_bandwidth(y=y, sr=sr, hop_length=hop)[0].mean()
    zcr    = librosa.feature.zero_crossing_rate(y=y, hop_length=hop)[0].mean()
    rms    = librosa.feature.rms(y=y, hop_length=hop)[0].mean()

    feat: dict = {}
    for i, v in enumerate(mfcc.mean(axis=1), start=1):
        feat[f"mfcc_{i}"] = float(v)
    for i, v in enumerate(chroma.mean(axis=1), start=1):
        feat[f"chroma_{i}"] = float(v)
    feat["spectral_centroid"]  = float(sc)
    feat["spectral_bandwidth"] = float(sb)
    feat["zcr"]                = float(zcr)
    feat["rms"]                = float(rms)
    return feat


# ─────────────────────────────── per-row processor ───────────────────────────

def process_row(row: pd.Series, clips_dir: Path) -> dict | None:
    """Download (if needed) and extract features for one CSV row."""
    track_name   = str(row["track_name"]).strip()
    track_artist = str(row["track_artist"]).strip()

    # 1. Reuse existing clip if present
    audio_path = find_existing_clip(clips_dir, track_name, track_artist)

    # 2. Download if not found locally
    if audio_path is None:
        log.info("Downloading: %s – %s", track_artist, track_name)
        audio_path = download_clip(track_name, track_artist, clips_dir)

    if audio_path is None or not Path(audio_path).exists():
        log.warning("SKIP (no audio): %s – %s", track_artist, track_name)
        return None

    # 3. Extract audio features
    try:
        features = extract_features(str(audio_path))
    except Exception as exc:
        log.error("Feature extraction failed for %s – %s: %s", track_artist, track_name, exc)
        return None

    # 4. Build output row  (handle both 'valence' and 'valence_tags' column names)
    valence_val = row.get("valence", row.get("valence_tags", ""))
    return {
        "track_name":   track_name,
        "track_artist": track_artist,
        "lyrics":       row.get("lyrics", ""),
        "audio_path":   str(audio_path),
        **features,
        "valence":      valence_val,
    }


# ─────────────────────────────── checkpoint helpers ──────────────────────────

def load_checkpoint(path: str) -> dict[str, dict]:
    """Load already-processed rows from a .jsonl checkpoint file."""
    done: dict[str, dict] = {}
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = f"{rec['track_name']}|||{rec['track_artist']}"
                done[key] = rec
            except Exception:
                pass
    log.info("Checkpoint: %d rows already done — skipping these.", len(done))
    return done


def append_checkpoint(path: str, record: dict) -> None:
    """Append one successfully processed row to the checkpoint file."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ─────────────────────────────── main ────────────────────────────────────────

def main():
    clips_dir = Path(CLIPS_DIR)
    clips_dir.mkdir(parents=True, exist_ok=True)

    # Load CSV
    log.info("Loading input CSV: %s", INPUT_CSV)
    df = pd.read_csv(INPUT_CSV)

    missing_cols = {"track_name", "track_artist"} - set(df.columns)
    if missing_cols:
        raise ValueError(f"Input CSV is missing required columns: {missing_cols}")

    if LIMIT is not None:
        df = df.head(LIMIT)
        log.info("LIMIT = %d  (set LIMIT = None to process all rows)", LIMIT)

    log.info("Total rows: %d", len(df))

    # Resume from checkpoint
    done = load_checkpoint(CHECKPOINT_FILE)
    rows_to_process = [
        row for _, row in df.iterrows()
        if f"{str(row['track_name']).strip()}|||{str(row['track_artist']).strip()}" not in done
    ]
    log.info(
        "To process: %d  |  Already done (checkpoint): %d",
        len(rows_to_process), len(done),
    )

    # Process rows with a thread pool
    results: list[dict] = list(done.values())
    failed = 0

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {
            executor.submit(process_row, row, clips_dir): row
            for row in rows_to_process
        }
        with tqdm(total=len(futures), desc="Processing tracks", unit="track") as pbar:
            for future in as_completed(futures):
                pbar.update(1)
                rec = future.result()
                if rec is not None:
                    results.append(rec)
                    append_checkpoint(CHECKPOINT_FILE, rec)
                else:
                    failed += 1

    log.info("Finished.  Success: %d  |  Failed / skipped: %d", len(results), failed)

    if not results:
        log.error("No features extracted — output CSV not written.")
        return

    # Build output DataFrame with canonical column order
    out_df = pd.DataFrame(results)

    id_cols     = ["track_name", "track_artist", "lyrics", "audio_path"]
    mfcc_cols   = [f"mfcc_{i}"   for i in range(1, N_MFCC + 1)]
    chroma_cols = [f"chroma_{i}" for i in range(1, 13)]
    scalar_cols = ["spectral_centroid", "spectral_bandwidth", "zcr", "rms"]
    target_col  = ["valence"]

    ordered = id_cols + mfcc_cols + chroma_cols + scalar_cols + target_col
    ordered = [c for c in ordered if c in out_df.columns]      # guard partial runs
    extra   = [c for c in out_df.columns if c not in ordered]  # preserve unexpected cols
    out_df  = out_df[ordered + extra]

    out_df.to_csv(OUTPUT_CSV, index=False)
    log.info("✔ Saved: %s  (%d rows × %d columns)", OUTPUT_CSV, len(out_df), len(out_df.columns))


# ─────────────────────────────── entry point ─────────────────────────────────

if __name__ == "__main__":
    main()