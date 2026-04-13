# main.py
# ── Imports from your separate module files ────────────────────────────
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import StandardScaler

# Each import maps to its file
from label_preprocessing import (
    compare_valence_distributions,
    decide_normalization,
    normalize_all_labels,
    ValenceNormalizer,
)

from lyrics_preprocessing import (
    preprocess_english_lyrics,
    preprocess_hindi_lyrics,
    remove_repeated_lines,
    handle_long_lyrics,
    preprocess_lyrics_pipeline,
)

from audio_features_preprocessing import (
    handle_missing_audio_features,
    apply_median_imputation,
    clip_audio_outliers,
    apply_outlier_clip,
    fit_audio_scaler,
    scale_audio_features,
)

from dataset_splitting import (
    split_spotify,
    get_bollywood_kfolds,
)

from dataset_alignment import (
    add_domain_indicator,
    verify_feature_alignment,
)

from sanity_checks import (
    run_full_sanity_checks,
)

# ── CONFIG — change paths if needed ───────────────────────────────────────
SPOTIFY_CSV    = "../dataset_creation/western_dataset.csv"
BOLLYWOOD_CSV  = "../dataset_creation/bollywood_final_hindi_lyrics.csv"
OUTPUT_DIR     = "pipeline_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD DATA
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 1: LOADING DATA")
print("="*60)

spotify_df    = pd.read_csv(SPOTIFY_CSV)
bollywood_df  = pd.read_csv(BOLLYWOOD_CSV)

print(f"Spotify   loaded: {spotify_df.shape}")
print(f"Bollywood loaded: {bollywood_df.shape}")

# ══════════════════════════════════════════════════════════════════════════
# STEP 2 — DROP MISSING LYRICS ROWS
# ══════════════════════════════════════════════════════════════════════════
# Songs with no lyrics cannot be used for the text encoder.
# Dropping is safer than imputing — there is no meaningful "average lyric".
print("\n" + "="*60)
print("STEP 2: DROPPING MISSING LYRICS")
print("="*60)

spotify_df   = spotify_df.dropna(subset=['lyrics']).reset_index(drop=True)
bollywood_df = bollywood_df.dropna(subset=['lyrics']).reset_index(drop=True)

print(f"Spotify   after drop: {spotify_df.shape}")   # expect ~1161
print(f"Bollywood after drop: {bollywood_df.shape}")  # expect ~233

# ══════════════════════════════════════════════════════════════════════════
# STEP 3 — COMPARE VALENCE DISTRIBUTIONS
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 3: VALENCE DISTRIBUTION ANALYSIS")
print("="*60)

ks_stat, ks_p = compare_valence_distributions(spotify_df, bollywood_df)
should_norm   = decide_normalization(spotify_df, bollywood_df)

# ══════════════════════════════════════════════════════════════════════════
# STEP 4 — SPLIT SPOTIFY  (MUST happen before any fitting)
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 4: SPLITTING SPOTIFY")
print("="*60)

sp_train, sp_val, sp_test = split_spotify(
    spotify_df,
    valence_col='valence',
    train_size=0.70,
    val_size=0.15,
    random_state=42
)

########################### this section was added in first correction step #################
sp_train_ids = set(sp_train['track_name'] + sp_train['track_artist'])
sp_val_ids   = set(sp_val['track_name']   + sp_val['track_artist'])
sp_test_ids  = set(sp_test['track_name']  + sp_test['track_artist'])

train_val_overlap  = sp_train_ids & sp_val_ids
train_test_overlap = sp_train_ids & sp_test_ids
val_test_overlap   = sp_val_ids   & sp_test_ids

print(f"Train/Val overlap  : {len(train_val_overlap)}")   # must be 0
print(f"Train/Test overlap : {len(train_test_overlap)}")  # must be 0
print(f"Val/Test overlap   : {len(val_test_overlap)}")    # must be 0
####################################################################################

# ══════════════════════════════════════════════════════════════════════════
# STEP 5 — PREPROCESS LYRICS
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 5: LYRICS PREPROCESSING")
print("="*60)

def clean_lyrics(df, language):
    df = df.copy()
    df['lyrics_clean'] = df['lyrics'].apply(
        lambda x: preprocess_lyrics_pipeline(
            x,
            language=language,
            max_tokens=512,
            strategy='truncate'
        )
    )
    empty = (df['lyrics_clean'].str.strip() == '').sum()
    print(f"  [{language}] Empty after cleaning: {empty} rows")
    return df

sp_train = clean_lyrics(sp_train, 'english')
sp_val   = clean_lyrics(sp_val,   'english')
sp_test  = clean_lyrics(sp_test,  'english')
bollywood_df = clean_lyrics(bollywood_df, 'hindi')


####################### this section was added in first correction step ############################
sp_train = sp_train[sp_train['lyrics_clean'].str.strip() != ''].reset_index(drop=True)
sp_val   = sp_val[sp_val['lyrics_clean'].str.strip() != ''].reset_index(drop=True)
sp_test  = sp_test[sp_test['lyrics_clean'].str.strip() != ''].reset_index(drop=True)
bollywood_df = bollywood_df[bollywood_df['lyrics_clean'].str.strip() != ''].reset_index(drop=True)

print(f"After empty lyrics drop:")
print(f"  sp_train   : {len(sp_train)}")
print(f"  sp_val     : {len(sp_val)}")
print(f"  sp_test    : {len(sp_test)}")
print(f"  bollywood  : {len(bollywood_df)}")
##########################################################################################################

# ══════════════════════════════════════════════════════════════════════════
# STEP 6 — BUILD AUDIO FEATURE MATRICES
# Your data already has pre-aggregated single values per feature,
# so we just select the columns in a fixed order and stack into numpy arrays.
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 6: BUILDING AUDIO FEATURE MATRICES")
print("="*60)

AUDIO_COLS = (
    [f'mfcc_{i}'   for i in range(1, 14)] +   # 13 cols
    [f'chroma_{i}' for i in range(1, 13)] +   # 12 cols
    ['spectral_centroid', 'spectral_bandwidth', 'zcr', 'rms']  # 4 cols
)                                               # total = 29 features
print(f"Audio feature columns ({len(AUDIO_COLS)}): {AUDIO_COLS}")

def to_audio_matrix(df):
    matrix = df[AUDIO_COLS].values.astype(np.float32)
    print(f"  Matrix shape: {matrix.shape}")
    return matrix

sp_train_audio = to_audio_matrix(sp_train)
sp_val_audio   = to_audio_matrix(sp_val)
sp_test_audio  = to_audio_matrix(sp_test)
bw_audio       = to_audio_matrix(bollywood_df)

# ══════════════════════════════════════════════════════════════════════════
# STEP 7 — HANDLE MISSING / INF VALUES IN AUDIO
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 7: AUDIO — MISSING VALUE IMPUTATION")
print("="*60)

def impute_with_medians(train_matrix, *other_matrices):
    """Fit medians on train, apply to all."""
    # Replace inf first
    train_matrix = np.where(np.isinf(train_matrix), np.nan, train_matrix)
    col_medians  = np.nanmedian(train_matrix, axis=0)

    # Fill train NaNs
    nan_mask = np.isnan(train_matrix)
    train_matrix[nan_mask] = np.take(col_medians, np.where(nan_mask)[1])

    results = [train_matrix]
    for mat in other_matrices:
        mat = np.where(np.isinf(mat), np.nan, mat)
        nm  = np.isnan(mat)
        mat[nm] = np.take(col_medians, np.where(nm)[1])
        results.append(mat)

    print(f"  NaN after imputation — train: {np.isnan(results[0]).sum()}")
    return results, col_medians

[sp_train_audio, sp_val_audio, sp_test_audio, bw_audio], col_medians = \
    impute_with_medians(sp_train_audio, sp_val_audio, sp_test_audio, bw_audio)

# ══════════════════════════════════════════════════════════════════════════
# STEP 8 — CLIP AUDIO OUTLIERS  (fit on train only)
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 8: AUDIO — OUTLIER CLIPPING (±4σ)")
print("="*60)

train_means = sp_train_audio.mean(axis=0)
train_stds  = sp_train_audio.std(axis=0)
lower_b     = train_means - 4 * train_stds
upper_b     = train_means + 4 * train_stds

def clip_matrix(mat, lo, hi, name):
    n = ((mat < lo) | (mat > hi)).sum()
    clipped = np.clip(mat, lo, hi)
    print(f"  {name}: clipped {n} values")
    return clipped

sp_train_audio = clip_matrix(sp_train_audio, lower_b, upper_b, "sp_train")
sp_val_audio   = clip_matrix(sp_val_audio,   lower_b, upper_b, "sp_val")
sp_test_audio  = clip_matrix(sp_test_audio,  lower_b, upper_b, "sp_test")
bw_audio       = clip_matrix(bw_audio,       lower_b, upper_b, "bollywood")

# ══════════════════════════════════════════════════════════════════════════
# STEP 9 — SCALE AUDIO FEATURES  (fit StandardScaler on train only)
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 9: AUDIO — STANDARD SCALING")
print("="*60)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
sp_train_audio = scaler.fit_transform(sp_train_audio)   # fit + transform
sp_val_audio   = scaler.transform(sp_val_audio)          # transform only
sp_test_audio  = scaler.transform(sp_test_audio)         # transform only
bw_audio       = scaler.transform(bw_audio)              # transform only

print(f"  Train post-scale → mean: {sp_train_audio.mean():.4f}, std: {sp_train_audio.std():.4f}")
print(f"  Val   post-scale → mean: {sp_val_audio.mean():.4f},  std: {sp_val_audio.std():.4f}")
print(f"  BW    post-scale → mean: {bw_audio.mean():.4f},  std: {bw_audio.std():.4f}")

# ══════════════════════════════════════════════════════════════════════════
# STEP 10 — NORMALIZE VALENCE LABELS  (fit on Spotify train labels only)
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 10: LABEL NORMALIZATION")
print("="*60)

sp_train_labels = sp_train['valence'].values.astype(np.float32)
sp_val_labels   = sp_val['valence'].values.astype(np.float32)
sp_test_labels  = sp_test['valence'].values.astype(np.float32)
bw_labels       = bollywood_df['valence'].values.astype(np.float32)

sp_train_norm, sp_val_norm, sp_test_norm, bw_norm, label_normalizer = \
    normalize_all_labels(sp_train_labels, sp_val_labels,
                         sp_test_labels, bw_labels)

# ══════════════════════════════════════════════════════════════════════════
# STEP 11 — ADD DOMAIN INDICATOR
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 11: DOMAIN INDICATOR")
print("="*60)

sp_train, bollywood_df = add_domain_indicator(sp_train, bollywood_df)
sp_val['domain']  = 0
sp_test['domain'] = 0
print("  domain=0 → Spotify, domain=1 → Bollywood")

# ══════════════════════════════════════════════════════════════════════════
# STEP 12 — K-FOLD FOR BOLLYWOOD
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 12: BOLLYWOOD K-FOLD")
print("="*60)

bw_folds = get_bollywood_kfolds(bollywood_df, n_splits=5, random_state=42)

# ══════════════════════════════════════════════════════════════════════════
# STEP 13 — VERIFY ALIGNMENT
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 13: FEATURE ALIGNMENT CHECK")
print("="*60)

verify_feature_alignment(
    sp_train_audio, bw_audio,
    sp_train['lyrics_clean'], bollywood_df['lyrics_clean']
)

# ══════════════════════════════════════════════════════════════════════════
# STEP 14 — SANITY CHECKS
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 14: SANITY CHECKS")
print("="*60)

issues = run_full_sanity_checks(
    sp_train_audio, sp_val_audio, sp_test_audio, bw_audio,
    sp_train_norm,  sp_val_norm,  sp_test_norm,  bw_norm,
    sp_train['lyrics_clean'], sp_val['lyrics_clean'],
    sp_test['lyrics_clean'],  bollywood_df['lyrics_clean']
)

# ══════════════════════════════════════════════════════════════════════════
# STEP 15 — SAVE ALL ARTIFACTS + PROCESSED DATA
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STEP 15: SAVING OUTPUTS")
print("="*60)

# Save preprocessing artifacts (needed at inference time)
joblib.dump(scaler,           os.path.join(OUTPUT_DIR, 'audio_scaler.pkl'))
joblib.dump(label_normalizer, os.path.join(OUTPUT_DIR, 'label_normalizer.pkl'))
joblib.dump(col_medians,      os.path.join(OUTPUT_DIR, 'col_medians.pkl'))
joblib.dump({'lower': lower_b, 'upper': upper_b},
                              os.path.join(OUTPUT_DIR, 'clip_bounds.pkl'))
joblib.dump(AUDIO_COLS,       os.path.join(OUTPUT_DIR, 'audio_cols.pkl'))

# Save processed DataFrames (lyrics + labels + domain)
sp_train_out = sp_train[['track_name', 'track_artist', 'lyrics_clean', 'domain']].copy()
sp_train_out['audio_features'] = list(sp_train_audio)
sp_train_out['label']          = sp_train_norm

sp_val_out = sp_val[['track_name', 'track_artist', 'lyrics_clean', 'domain']].copy()
sp_val_out['audio_features'] = list(sp_val_audio)
sp_val_out['label']          = sp_val_norm

sp_test_out = sp_test[['track_name', 'track_artist', 'lyrics_clean', 'domain']].copy()
sp_test_out['audio_features'] = list(sp_test_audio)
sp_test_out['label']          = sp_test_norm

bw_out = bollywood_df[['track_name', 'track_artist', 'lyrics_clean', 'domain']].copy()
bw_out['audio_features'] = list(bw_audio)
bw_out['label']          = bw_norm

# Save as parquet (preserves numpy arrays cleanly; CSV can't store arrays)
sp_train_out.to_parquet(os.path.join(OUTPUT_DIR, 'sp_train.parquet'))
sp_val_out.to_parquet(  os.path.join(OUTPUT_DIR, 'sp_val.parquet'))
sp_test_out.to_parquet( os.path.join(OUTPUT_DIR, 'sp_test.parquet'))
bw_out.to_parquet(      os.path.join(OUTPUT_DIR, 'bw_processed.parquet'))
joblib.dump(bw_folds, os.path.join(OUTPUT_DIR, 'bw_kfolds.pkl'))

# Save raw numpy audio arrays separately (faster to load during training)
np.save(os.path.join(OUTPUT_DIR, 'sp_train_audio.npy'), sp_train_audio)
np.save(os.path.join(OUTPUT_DIR, 'sp_val_audio.npy'),   sp_val_audio)
np.save(os.path.join(OUTPUT_DIR, 'sp_test_audio.npy'),  sp_test_audio)
np.save(os.path.join(OUTPUT_DIR, 'bw_audio.npy'),       bw_audio)

np.save(os.path.join(OUTPUT_DIR, 'sp_train_labels.npy'), sp_train_norm)
np.save(os.path.join(OUTPUT_DIR, 'sp_val_labels.npy'),   sp_val_norm)
np.save(os.path.join(OUTPUT_DIR, 'sp_test_labels.npy'),  sp_test_norm)
np.save(os.path.join(OUTPUT_DIR, 'bw_labels.npy'),       bw_norm)

print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
print("\nFiles saved:")
for f in sorted(os.listdir(OUTPUT_DIR)):
    size = os.path.getsize(os.path.join(OUTPUT_DIR, f))
    print(f"  {f:<35} {size/1024:.1f} KB")

# ══════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("PIPELINE COMPLETE — SUMMARY")
print("="*60)
print(f"  Spotify train : {sp_train_audio.shape[0]} songs, "
      f"{sp_train_audio.shape[1]} audio features")
print(f"  Spotify val   : {sp_val_audio.shape[0]} songs")
print(f"  Spotify test  : {sp_test_audio.shape[0]} songs")
print(f"  Bollywood     : {bw_audio.shape[0]} songs, 5-fold CV")
print(f"  Label range   : [{min(sp_train_norm.min(), bw_norm.min()):.3f}, "
      f"{max(sp_train_norm.max(), bw_norm.max()):.3f}] (z-scored)")
print(f"  Issues found  : {len(issues)}")
print("="*60)

if len(issues) == 0:
    print("Dataset is model-ready. Proceed to model training.")
else:
    print("Fix the above issues before training.")