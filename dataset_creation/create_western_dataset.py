# extract_audio_features.py
# ══════════════════════════════════════════════════════════════════════════
# CONFIG — set your paths here
# ══════════════════════════════════════════════════════════════════════════
CLIPS_FOLDER    = "clips"                  # folder containing all .mp3 files
INPUT_CSV       = "features_lyrics_valance.csv"            # existing CSV with track_name, track_artist, lyrics, valence
OUTPUT_CSV      = "western_dataset.csv"   # output CSV with all features added
AUDIO_FORMAT    = ".mp3"                   # file extension to look for

# Librosa config — must match original extraction exactly
SAMPLE_RATE     = 22050    # librosa default — do not change
N_MFCC          = 13       # number of MFCC coefficients — must match original
HOP_LENGTH      = 512      # librosa default
N_FFT           = 2048     # librosa default
N_CHROMA        = 12       # number of chroma bins — must match original

# Matching config
FUZZY_THRESHOLD = 80       # minimum similarity score (0-100) for filename matching
                           # lower = more lenient, higher = stricter

# ══════════════════════════════════════════════════════════════════════════
# IMPORTS
# ══════════════════════════════════════════════════════════════════════════
import os
import re
import numpy as np
import pandas as pd
import librosa
from thefuzz import fuzz
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD EXISTING CSV
# ══════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 1: LOADING EXISTING CSV")
print("=" * 60)

df = pd.read_csv(INPUT_CSV)
print(f"Loaded CSV: {df.shape}")
print(f"Columns   : {df.columns.tolist()}")

# Validate required columns
required_cols = ['track_name', 'track_artist', 'lyrics', 'valence']
missing = [c for c in required_cols if c not in df.columns]
assert not missing, f"Missing columns in CSV: {missing}"

# Drop rows with missing valence or track_name — can't use without these
df = df.dropna(subset=['track_name', 'valence']).reset_index(drop=True)
print(f"After dropping missing valence/track_name: {len(df)} rows")

# ══════════════════════════════════════════════════════════════════════════
# STEP 2 — SCAN CLIPS FOLDER
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 2: SCANNING CLIPS FOLDER")
print("=" * 60)

all_clips = [
    f for f in os.listdir(CLIPS_FOLDER)
    if f.lower().endswith(AUDIO_FORMAT)
]
print(f"Found {len(all_clips)} audio files in '{CLIPS_FOLDER}'")

# ══════════════════════════════════════════════════════════════════════════
# STEP 3 — BUILD FILENAME → CSV ROW MATCHER
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 3: MATCHING FILENAMES TO CSV ROWS")
print("=" * 60)

def normalize_string(s: str) -> str:
    """
    Normalize a string for matching:
    - lowercase
    - replace underscores with spaces
    - remove special characters that vary between filename and CSV
    - collapse multiple spaces
    """
    s = str(s).lower()
    s = s.replace('_', ' ')
    s = re.sub(r'[^\w\s]', '', s)   # remove punctuation
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def filename_to_search_string(filename: str) -> str:
    """
    Convert a filename like:
      'A_Boogie_Wit_da_Hoodie_Pretending_(feat._Jessie_Reyez).mp3'
    to a normalized search string:
      'a boogie wit da hoodie pretending feat jessie reyez'
    """
    name = os.path.splitext(filename)[0]   # remove .mp3
    return normalize_string(name)


def make_csv_key(row) -> str:
    """
    Combine artist + track_name from CSV row into a normalized string
    for matching against the filename.
    """
    artist = str(row['track_artist']).split('|')[0]  # take first artist only
    title  = str(row['track_name'])
    return normalize_string(f"{artist} {title}")


# Build lookup: normalized_csv_key → row index
csv_keys = {}
for idx, row in df.iterrows():
    key = make_csv_key(row)
    csv_keys[key] = idx


def find_best_csv_match(filename: str, csv_keys: dict,
                        threshold: int = FUZZY_THRESHOLD):
    """
    Find the best matching CSV row for a given filename using
    fuzzy string matching.

    Returns (row_index, score) or (None, 0) if no match above threshold.

    WHY fuzzy matching:
    - Filename: 'a boogie wit da hoodie pretending feat jessie reyez'
    - CSV key : 'a boogie wit da hoodie pretending'
    - Exact match fails, fuzzy match scores ~85 — correct match found
    """
    search_str = filename_to_search_string(filename)

    best_idx   = None
    best_score = 0

    for csv_key, row_idx in csv_keys.items():
        # Use partial ratio — handles cases where filename has
        # extra info (remix tags, feat. info) not in CSV title
        score = fuzz.token_sort_ratio(search_str, csv_key)
        if score > best_score:
            best_score = score
            best_idx   = row_idx

    if best_score >= threshold:
        return best_idx, best_score
    return None, best_score


# Run matching for all clips
print("Matching filenames to CSV rows...")
match_results = {}   # filename → (row_idx, score)
unmatched     = []

for clip in tqdm(all_clips, desc="Matching"):
    row_idx, score = find_best_csv_match(clip, csv_keys)
    if row_idx is not None:
        match_results[clip] = (row_idx, score)
    else:
        unmatched.append((clip, score))

print(f"\nMatched  : {len(match_results)} / {len(all_clips)} clips")
print(f"Unmatched: {len(unmatched)} clips (below threshold={FUZZY_THRESHOLD})")

if unmatched:
    print("\nUnmatched files (top 10):")
    for fname, score in sorted(unmatched, key=lambda x: -x[1])[:10]:
        print(f"  score={score:3d}  {fname}")
    print("  → Lower FUZZY_THRESHOLD in config if these should be matched")

# ══════════════════════════════════════════════════════════════════════════
# STEP 4 — AUDIO FEATURE EXTRACTION
# Same method and config as original extraction pipeline
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 4: EXTRACTING AUDIO FEATURES")
print("=" * 60)

def extract_features(audio_path: str) -> dict | None:
    """
    Extract 29 audio features using Librosa.
    Identical method to original extraction:
      - mfcc_1  to mfcc_13  : mean of each MFCC coefficient across frames
      - chroma_1 to chroma_12: mean of each chroma bin across frames
      - spectral_centroid     : mean across frames
      - spectral_bandwidth    : mean across frames
      - zcr                   : mean across frames
      - rms                   : mean across frames

    Returns None if file is corrupted or too short to process.
    """
    try:
        # Load audio — mono, resampled to SAMPLE_RATE
        y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)

        # Skip clips that are too short (< 1 second)
        if len(y) < sr:
            print(f"  SKIP (too short): {os.path.basename(audio_path)}")
            return None

        features = {}

        # ── MFCCs (13 coefficients) ────────────────────────
        mfcc = librosa.feature.mfcc(
            y=y, sr=sr,
            n_mfcc=N_MFCC,
            hop_length=HOP_LENGTH,
            n_fft=N_FFT
        )
        for i in range(N_MFCC):
            features[f'mfcc_{i+1}'] = float(np.mean(mfcc[i]))

        # ── Chroma (12 bins) ───────────────────────────────
        chroma = librosa.feature.chroma_stft(
            y=y, sr=sr,
            n_chroma=N_CHROMA,
            hop_length=HOP_LENGTH,
            n_fft=N_FFT
        )
        for i in range(N_CHROMA):
            features[f'chroma_{i+1}'] = float(np.mean(chroma[i]))

        # ── Spectral centroid ──────────────────────────────
        spec_centroid = librosa.feature.spectral_centroid(
            y=y, sr=sr,
            hop_length=HOP_LENGTH,
            n_fft=N_FFT
        )
        features['spectral_centroid'] = float(np.mean(spec_centroid))

        # ── Spectral bandwidth ─────────────────────────────
        spec_bandwidth = librosa.feature.spectral_bandwidth(
            y=y, sr=sr,
            hop_length=HOP_LENGTH,
            n_fft=N_FFT
        )
        features['spectral_bandwidth'] = float(np.mean(spec_bandwidth))

        # ── Zero crossing rate ─────────────────────────────
        zcr = librosa.feature.zero_crossing_rate(
            y=y,
            hop_length=HOP_LENGTH
        )
        features['zcr'] = float(np.mean(zcr))

        # ── RMS energy ────────────────────────────────────
        rms = librosa.feature.rms(
            y=y,
            hop_length=HOP_LENGTH,
            frame_length=N_FFT
        )
        features['rms'] = float(np.mean(rms))

        return features

    except Exception as e:
        print(f"  ERROR ({os.path.basename(audio_path)}): {e}")
        return None


# ── Run extraction for all matched clips ──────────────────
AUDIO_COLS = (
    [f'mfcc_{i}'   for i in range(1, 14)] +
    [f'chroma_{i}' for i in range(1, 13)] +
    ['spectral_centroid', 'spectral_bandwidth', 'zcr', 'rms']
)

rows_out      = []
failed_clips  = []

for clip_name, (row_idx, match_score) in tqdm(
        match_results.items(), desc="Extracting"):

    audio_path = os.path.join(CLIPS_FOLDER, clip_name)
    features   = extract_features(audio_path)

    if features is None:
        failed_clips.append(clip_name)
        continue

    # Pull metadata + labels from CSV row
    csv_row = df.iloc[row_idx]

    out_row = {
        'track_name'  : csv_row['track_name'],
        'track_artist': csv_row['track_artist'],
        'lyrics'      : csv_row.get('lyrics', ''),
        'audio_path'  : os.path.join(CLIPS_FOLDER, clip_name),
        'match_score' : match_score,
    }

    # Add all 29 audio features
    for col in AUDIO_COLS:
        out_row[col] = features[col]

    # Add valence label
    out_row['valence'] = float(csv_row['valence'])

    rows_out.append(out_row)

print(f"\nExtracted : {len(rows_out)} songs")
print(f"Failed    : {len(failed_clips)} clips (corrupted/too short)")

if failed_clips:
    print("Failed clips:")
    for f in failed_clips:
        print(f"  {f}")

# ══════════════════════════════════════════════════════════════════════════
# STEP 5 — BUILD AND VALIDATE OUTPUT CSV
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 5: BUILDING OUTPUT CSV")
print("=" * 60)

out_df = pd.DataFrame(rows_out)

# Define final column order — matches original CSV structure exactly
final_cols = (
    ['track_name', 'track_artist', 'lyrics', 'audio_path'] +
    AUDIO_COLS +
    ['valence']
)
out_df = out_df[final_cols]

# ── Validation ─────────────────────────────────────────────
print(f"Output shape : {out_df.shape}")
print(f"Columns      : {out_df.columns.tolist()}")
print(f"NaN values   :")
nan_counts = out_df.isnull().sum()
nan_counts = nan_counts[nan_counts > 0]
if len(nan_counts):
    print(nan_counts)
else:
    print("  None")

print(f"\nValence stats:")
print(f"  mean : {out_df['valence'].mean():.4f}")
print(f"  std  : {out_df['valence'].std():.4f}")
print(f"  min  : {out_df['valence'].min():.4f}")
print(f"  max  : {out_df['valence'].max():.4f}")

print(f"\nSample audio feature ranges:")
for col in ['mfcc_1', 'chroma_1', 'spectral_centroid', 'zcr', 'rms']:
    print(f"  {col:<22}: "
          f"min={out_df[col].min():.4f}, "
          f"max={out_df[col].max():.4f}, "
          f"mean={out_df[col].mean():.4f}")

# ── Save ───────────────────────────────────────────────────
out_df.to_csv(OUTPUT_CSV, index=False)
print(f"\nSaved to: {OUTPUT_CSV}")

# ── Summary ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("EXTRACTION COMPLETE")
print("=" * 60)
print(f"  Total clips found    : {len(all_clips)}")
print(f"  Matched to CSV       : {len(match_results)}")
print(f"  Successfully extracted: {len(rows_out)}")
print(f"  Failed extraction    : {len(failed_clips)}")
print(f"  Unmatched clips      : {len(unmatched)}")
print(f"  Output CSV           : {OUTPUT_CSV}")
print(f"  Output shape         : {out_df.shape}")