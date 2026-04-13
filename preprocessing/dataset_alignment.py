import pandas as pd
import numpy as np

def add_domain_indicator(
    spotify_df: pd.DataFrame,
    bollywood_df: pd.DataFrame
) -> tuple:
    """
    Domain indicator feature: 0 = Spotify (English), 1 = Bollywood (Hindi).
    
    WHY this helps the model:
    
    1. Explicit signal: the model can learn domain-specific biases.
       e.g., "Bollywood valence labels tend to cluster mid-range" 
       vs "Spotify labels are more uniform"
    
    2. Domain adaptation: allows the model to weight predictions 
       differently per domain without domain-specific heads
    
    3. Interpretability: attention over domain token reveals how 
       much the model relies on this signal
    
    NOTE: At inference on a new song, you MUST know the domain to 
    set this correctly. It's not a cheat — it's honest metadata.
    """
    spotify_df   = spotify_df.copy()
    bollywood_df = bollywood_df.copy()

    spotify_df['domain']   = 0
    bollywood_df['domain'] = 1

    return spotify_df, bollywood_df


def verify_feature_alignment(
    sp_audio: np.ndarray,
    bw_audio: np.ndarray,
    sp_lyrics_col: pd.Series,
    bw_lyrics_col: pd.Series
):
    """
    Check that both datasets have identical feature dimensions
    before passing to the model.
    """
    assert sp_audio.shape[1] == bw_audio.shape[1], (
        f"Audio feature mismatch: Spotify={sp_audio.shape[1]}, "
        f"Bollywood={bw_audio.shape[1]}"
    )
    print(f"Audio features aligned: {sp_audio.shape[1]} dims each")

    sp_empty = (sp_lyrics_col == '').sum()
    bw_empty = (bw_lyrics_col == '').sum()
    print(f"Empty lyrics — Spotify: {sp_empty}, Bollywood: {bw_empty}")

    print("Feature alignment: PASS")


def build_combined_dataset(
    sp_train: pd.DataFrame,
    bw_train: pd.DataFrame,
    sp_audio_scaled: np.ndarray,
    bw_audio_scaled: np.ndarray,
    sp_labels_norm: np.ndarray,
    bw_labels_norm: np.ndarray
) -> pd.DataFrame:
    """
    Combine Spotify train and Bollywood train into a unified DataFrame
    for joint training. Add domain indicator.
    
    Structure of each row:
      - lyrics_clean   : preprocessed lyrics string
      - audio_features : np.ndarray (58,) — will be collated by DataLoader
      - label          : float (z-scored valence)
      - domain         : int (0=Spotify, 1=Bollywood)
    """
    sp_combined = sp_train.copy()
    sp_combined['audio_features'] = list(sp_audio_scaled)
    sp_combined['label']          = sp_labels_norm
    sp_combined['domain']         = 0

    bw_combined = bw_train.copy()
    bw_combined['audio_features'] = list(bw_audio_scaled)
    bw_combined['label']          = bw_labels_norm
    bw_combined['domain']         = 1

    combined = pd.concat([sp_combined, bw_combined], ignore_index=True)
    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

    print(f"Combined dataset: {len(combined)} rows")
    print(f"  Spotify : {(combined['domain'] == 0).sum()}")
    print(f"  Bollywood: {(combined['domain'] == 1).sum()}")

    return combined