import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import pandas as pd



#--------------- Combine Librosa Features into a Single Vector -------------



def extract_feature_vector(row: dict) -> np.ndarray:
    """
    Combine all Librosa features into a flat 1D vector per song.
    
    Feature dimensions (typical Librosa defaults):
      - MFCC           : 13 coefficients (mean + std) = 26 values
      - Chroma         : 12 bins (mean + std) = 24 values
      - Spectral centroid: 1 (mean + std) = 2 values
      - Spectral bandwidth: 1 (mean + std) = 2 values
      - Zero-crossing rate: 1 (mean + std) = 2 values
      - RMS energy     : 1 (mean + std) = 2 values
      Total            : 58 values
    
    WHY mean + std?
    - Songs have variable length → you can't directly concatenate raw frames
    - Mean captures average spectral character (pitch, brightness, energy)
    - Std captures variation/dynamics (important for valence — energetic vs. flat)
    - This is the standard temporal aggregation for fixed-size audio representations
    """
    def safe_get(key, expected_len):
        val = row.get(key)
        if val is None:
            return np.zeros(expected_len)
        arr = np.array(val, dtype=np.float32).flatten()
        if len(arr) != expected_len:
            # Pad or truncate to expected length
            padded = np.zeros(expected_len)
            padded[:min(len(arr), expected_len)] = arr[:expected_len]
            return padded
        return arr

    feature_parts = [
        safe_get('mfcc_mean', 13),
        safe_get('mfcc_std',  13),
        safe_get('chroma_mean', 12),
        safe_get('chroma_std',  12),
        safe_get('spectral_centroid_mean', 1),
        safe_get('spectral_centroid_std',  1),
        safe_get('spectral_bandwidth_mean', 1),
        safe_get('spectral_bandwidth_std',  1),
        safe_get('zcr_mean', 1),
        safe_get('zcr_std',  1),
        safe_get('rms_mean', 1),
        safe_get('rms_std',  1),
    ]

    return np.concatenate(feature_parts)


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Convert a DataFrame of feature dicts to a 2D matrix [n_songs, n_features]."""
    vectors = [extract_feature_vector(row) for _, row in df.iterrows()]
    matrix  = np.stack(vectors, axis=0)
    print(f"Feature matrix shape: {matrix.shape}")
    return matrix





#----------------- Handle Missing Values ---------------------#




def handle_missing_audio_features(matrix: np.ndarray) -> np.ndarray:
    """
    Missing values in audio features can come from:
      - Silent tracks (RMS ≈ 0, ZCR = NaN)
      - Librosa failures on corrupted audio
      - Zero-division in spectral features for very short clips
    
    Strategy: column-wise median imputation.
    WHY median, not mean?
    - Audio features (especially spectral centroid) can have extreme outliers
    - Median is robust to those outliers
    - This must be computed on TRAIN set only — see imputer usage below
    """
    nan_count = np.isnan(matrix).sum()
    inf_count = np.isinf(matrix).sum()
    
    print(f"NaN count: {nan_count}, Inf count: {inf_count}")

    # Replace inf with NaN first
    matrix = np.where(np.isinf(matrix), np.nan, matrix)

    # Compute column medians ignoring NaN — from TRAIN ONLY
    col_medians = np.nanmedian(matrix, axis=0)

    # Fill NaN with column medians
    nan_mask = np.isnan(matrix)
    matrix[nan_mask] = np.take(col_medians, np.where(nan_mask)[1])

    print(f"After imputation — NaN count: {np.isnan(matrix).sum()}")
    return matrix, col_medians


def apply_median_imputation(matrix: np.ndarray, col_medians: np.ndarray) -> np.ndarray:
    """Apply pre-computed medians (from train) to val/test/bollywood."""
    matrix = np.where(np.isinf(matrix), np.nan, matrix)
    nan_mask = np.isnan(matrix)
    matrix[nan_mask] = np.take(col_medians, np.where(nan_mask)[1])
    return matrix




#--------------- Handle Outliers -----------------------#




def clip_audio_outliers(matrix: np.ndarray, n_std: float = 4.0) -> tuple:
    """
    Audio features like spectral centroid can have extreme values from:
      - Very short clips, silence, or noise
      - Corrupted audio files
    
    Strategy: clip at ±N standard deviations from the column mean.
    WHY 4 std? Aggressive enough to remove true outliers, conservative
    enough to keep natural variation in dynamic recordings.
    
    ALWAYS compute bounds from TRAIN only, apply to all sets.
    """
    col_means = matrix.mean(axis=0)
    col_stds  = matrix.std(axis=0)

    lower_bounds = col_means - n_std * col_stds
    upper_bounds = col_means + n_std * col_stds

    clipped = np.clip(matrix, lower_bounds, upper_bounds)

    n_clipped = ((matrix < lower_bounds) | (matrix > upper_bounds)).sum()
    print(f"Clipped {n_clipped} outlier values across all features")

    return clipped, lower_bounds, upper_bounds


def apply_outlier_clip(matrix, lower_bounds, upper_bounds):
    """Apply pre-computed bounds (from train) to downstream sets."""
    return np.clip(matrix, lower_bounds, upper_bounds)



#------------------------------ StandardScaler (Leakage-Free) -----------------------------#




def fit_audio_scaler(train_matrix: np.ndarray, scaler_path: str = 'audio_scaler.pkl'):
    """
    WHY StandardScaler on audio features?
    
    MFCCs range roughly -200 to +200
    ZCR ranges roughly 0.0 to 0.5
    RMS ranges roughly 0.0 to 0.1
    Spectral centroid ranges roughly 500 to 8000 Hz
    
    Without scaling, large-magnitude features (MFCC, centroid) will dominate
    gradient updates — the model ignores RMS and ZCR entirely. StandardScaler
    forces all features to mean=0, std=1 so each contributes equally.
    
    RULE: fit ONLY on train, apply everywhere else.
    """
    scaler = StandardScaler()
    scaler.fit(train_matrix)

    # Persist scaler — needed at inference time to process new songs
    joblib.dump(scaler, scaler_path)
    print(f"Scaler fitted and saved to '{scaler_path}'")
    print(f"  Feature means: min={scaler.mean_.min():.3f}, max={scaler.mean_.max():.3f}")
    print(f"  Feature stds : min={scaler.scale_.min():.3f}, max={scaler.scale_.max():.3f}")

    return scaler


def scale_audio_features(
    sp_train_matrix, sp_val_matrix, sp_test_matrix, bw_matrix
):
    """
    Full audio normalization pipeline with correct ordering.
    
    Order:
      1. Handle missing values (train → compute medians → apply to all)
      2. Handle outliers    (train → compute bounds  → apply to all)
      3. StandardScaler     (train → fit             → transform all)
    """
    # Step 1: Imputation
    sp_train_matrix, col_medians = handle_missing_audio_features(sp_train_matrix)
    sp_val_matrix   = apply_median_imputation(sp_val_matrix,  col_medians)
    sp_test_matrix  = apply_median_imputation(sp_test_matrix, col_medians)
    bw_matrix       = apply_median_imputation(bw_matrix,      col_medians)

    # Step 2: Outlier clipping
    sp_train_matrix, lower_b, upper_b = clip_audio_outliers(sp_train_matrix)
    sp_val_matrix  = apply_outlier_clip(sp_val_matrix,  lower_b, upper_b)
    sp_test_matrix = apply_outlier_clip(sp_test_matrix, lower_b, upper_b)
    bw_matrix      = apply_outlier_clip(bw_matrix,      lower_b, upper_b)

    # Step 3: Scaling
    scaler = fit_audio_scaler(sp_train_matrix)

    sp_train_scaled = scaler.transform(sp_train_matrix)
    sp_val_scaled   = scaler.transform(sp_val_matrix)
    sp_test_scaled  = scaler.transform(sp_test_matrix)
    bw_scaled       = scaler.transform(bw_matrix)

    print("\nPost-scaling sanity (train should be ≈ mean=0, std=1):")
    print(f"  Train mean: {sp_train_scaled.mean():.4f}, std: {sp_train_scaled.std():.4f}")

    artifacts = {
        'col_medians': col_medians,
        'lower_bounds': lower_b,
        'upper_bounds': upper_b,
        'scaler': scaler
    }

    return sp_train_scaled, sp_val_scaled, sp_test_scaled, bw_scaled, artifacts