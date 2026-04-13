
#---------------- compare distribution ----------------#


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

def compare_valence_distributions(spotify_df, bollywood_df, valence_col='valence'):
    """
    Step 1: Compare valence distributions across both datasets.
    This is the diagnostic step — always do this before deciding on normalization.
    """
    sp_vals = spotify_df[valence_col].dropna()
    bw_vals = bollywood_df[valence_col].dropna()

    print("=" * 50)
    print("VALENCE DISTRIBUTION COMPARISON")
    print("=" * 50)
    
    for name, vals in [("Spotify", sp_vals), ("Bollywood", bw_vals)]:
        print(f"\n{name}:")
        print(f"  Count   : {len(vals)}")
        print(f"  Mean    : {vals.mean():.4f}")
        print(f"  Std     : {vals.std():.4f}")
        print(f"  Min     : {vals.min():.4f}")
        print(f"  Max     : {vals.max():.4f}")
        print(f"  Skew    : {stats.skew(vals):.4f}")
        print(f"  Kurtosis: {stats.kurtosis(vals):.4f}")

    # KS test — checks if two samples come from the same distribution
    ks_stat, ks_p = stats.ks_2samp(sp_vals, bw_vals)
    print(f"\nKolmogorov-Smirnov Test:")
    print(f"  KS Statistic: {ks_stat:.4f}")
    print(f"  p-value     : {ks_p:.4f}")
    print(f"  Distributions are {'DIFFERENT' if ks_p < 0.05 else 'SIMILAR'} (α=0.05)")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    # Histogram overlay
    axes[0].hist(sp_vals, bins=30, alpha=0.6, label='Spotify', color='steelblue', density=True)
    axes[0].hist(bw_vals, bins=20, alpha=0.6, label='Bollywood', color='coral', density=True)
    axes[0].set_title('Valence Distribution')
    axes[0].set_xlabel('Valence')
    axes[0].set_ylabel('Density')
    axes[0].legend()

    # KDE plot
    sp_vals.plot.kde(ax=axes[1], label='Spotify', color='steelblue')
    bw_vals.plot.kde(ax=axes[1], label='Bollywood', color='coral')
    axes[1].set_title('KDE Comparison')
    axes[1].set_xlabel('Valence')
    axes[1].legend()

    # Box plots
    axes[2].boxplot([sp_vals, bw_vals], labels=['Spotify', 'Bollywood'])
    axes[2].set_title('Box Plot Comparison')
    axes[2].set_ylabel('Valence')

    plt.tight_layout()
    plt.savefig('valence_distribution_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

    return ks_stat, ks_p



# ------------- Decide normalization ------------------------#



def decide_normalization(spotify_df, bollywood_df, valence_col='valence'):
    """
    Decision logic for normalization.
    
    Rule: Normalize if ANY of these conditions hold:
      1. KS test p < 0.05 (distributions differ significantly)
      2. |mean_spotify - mean_bollywood| > 0.1
      3. |std_spotify - std_bollywood| > 0.15
    
    Even if both are 0-1, the MODEL sees different numeric landscapes
    for the same concept of "happiness". Z-scoring forces both onto
    the same scale: mean=0, std=1. This is the safe default.
    """
    sp_vals = spotify_df[valence_col].dropna()
    bw_vals = bollywood_df[valence_col].dropna()

    mean_diff = abs(sp_vals.mean() - bw_vals.mean())
    std_diff  = abs(sp_vals.std() - bw_vals.std())
    ks_stat, ks_p = stats.ks_2samp(sp_vals, bw_vals)

    should_normalize = (ks_p < 0.05) or (mean_diff > 0.1) or (std_diff > 0.15)

    print(f"Mean difference  : {mean_diff:.4f}  {'⚠' if mean_diff > 0.1 else '✓'}")
    print(f"Std difference   : {std_diff:.4f}  {'⚠' if std_diff > 0.15 else '✓'}")
    print(f"KS p-value       : {ks_p:.4f}  {'⚠ Distributions differ' if ks_p < 0.05 else '✓ Similar'}")
    print(f"\nDecision         : {'NORMALIZE' if should_normalize else 'RAW VALUES OK'}")

    return should_normalize




#------------- correct z-score normalization ------------------------#




from sklearn.preprocessing import StandardScaler

class ValenceNormalizer:
    """
    Z-score normalizer fitted ONLY on Spotify train set.
    
    WHY only train set?
    - Val/test sets simulate "unseen" data at inference time
    - If you compute mean/std on val or test, you leak future information
      into the model's reference frame — it would perform better in
      evaluation than in production (optimistic bias)
    - Bollywood is a separate domain; fitting on it would contaminate
      the Spotify-learned statistics
    """
    def __init__(self):
        self.mean_ = None
        self.std_  = None
        self.fitted = False

    def fit(self, spotify_train_labels: np.ndarray):
        """Fit ONLY on Spotify training labels."""
        self.mean_ = spotify_train_labels.mean()
        self.std_  = spotify_train_labels.std()
        self.fitted = True
        print(f"Normalizer fitted → mean={self.mean_:.4f}, std={self.std_:.4f}")
        return self

    def transform(self, labels: np.ndarray) -> np.ndarray:
        """Apply the Spotify-train statistics to any label array."""
        assert self.fitted, "Call .fit() before .transform()"
        return (labels - self.mean_) / (self.std_ + 1e-8)

    def inverse_transform(self, normalized: np.ndarray) -> np.ndarray:
        """Convert predictions back to 0-1 scale for evaluation."""
        assert self.fitted
        return (normalized * self.std_) + self.mean_

    def fit_transform(self, spotify_train_labels: np.ndarray) -> np.ndarray:
        self.fit(spotify_train_labels)
        return self.transform(spotify_train_labels)


def normalize_all_labels(
    sp_train_labels, sp_val_labels, sp_test_labels, bw_labels
):
    """
    Full normalization pipeline — correct order matters.
    
    Step 1: Split first (done in Part 4)
    Step 2: Fit normalizer on train only
    Step 3: Transform all splits with the SAME fitted normalizer
    """
    normalizer = ValenceNormalizer()

    sp_train_norm = normalizer.fit_transform(sp_train_labels)   # fit + transform
    sp_val_norm   = normalizer.transform(sp_val_labels)          # transform only
    sp_test_norm  = normalizer.transform(sp_test_labels)         # transform only
    bw_norm       = normalizer.transform(bw_labels)              # transform only

    print("\nPost-normalization statistics:")
    for name, arr in [
        ("Spotify Train", sp_train_norm),
        ("Spotify Val",   sp_val_norm),
        ("Spotify Test",  sp_test_norm),
        ("Bollywood",     bw_norm)
    ]:
        print(f"  {name:<15} mean={arr.mean():+.3f}  std={arr.std():.3f}  "
              f"min={arr.min():.3f}  max={arr.max():.3f}")

    return sp_train_norm, sp_val_norm, sp_test_norm, bw_norm, normalizer




#------------- handle skew and outliers ----------------#





def handle_skewed_valence(labels: np.ndarray, clip_percentile: float = 1.0):
    """
    Use ONLY when skew > 1.0 or < -1.0 (check with scipy.stats.skew()).
    
    Two strategies:
      A) Clipping: removes extreme values before normalization
         - Conservative, preserves distribution shape
      B) Log transform: for heavy right skew (skew > 2)
         - More aggressive, changes scale interpretation
    
    Strategy A is almost always sufficient for valence.
    Apply clipping BEFORE fitting the normalizer — on TRAIN ONLY.
    """
    low  = np.percentile(labels, clip_percentile)
    high = np.percentile(labels, 100 - clip_percentile)
    
    clipped = np.clip(labels, low, high)
    
    print(f"Clipping [{low:.3f}, {high:.3f}] → "
          f"removed {(labels < low).sum() + (labels > high).sum()} outliers")
    
    return clipped, low, high


def apply_clip_to_downstream(labels, low, high):
    """
    Apply the SAME clip bounds (from train) to val/test/bollywood.
    Do NOT recompute percentiles on val/test — that's leakage.
    """
    return np.clip(labels, low, high)