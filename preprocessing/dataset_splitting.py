from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
import numpy as np
import pandas as pd

def split_spotify(df: pd.DataFrame, valence_col: str = 'valence',
                  train_size: float = 0.70, val_size: float = 0.15,
                  random_state: int = 42):
    """
    Stratified split for Spotify.
    
    WHY stratified?
    - Valence is continuous, but we bin it for stratification to ensure
      each split has the same proportion of low/mid/high valence songs
    - Prevents accidental splits where train is mostly high-valence
      and test is mostly low-valence
    
    Splitting order: train+val vs test first, then train vs val.
    This ensures test set is NEVER touched during any fitting step.
    """
    test_size = 1.0 - train_size - val_size  # 0.15

    # Bin valence for stratification (10 bins = deciles)
    df = df.copy()
    df['_valence_bin'] = pd.qcut(df[valence_col], q=10, labels=False, duplicates='drop')

    train_val, test = train_test_split(
        df,
        test_size=test_size,
        stratify=df['_valence_bin'],
        random_state=random_state
    )

    val_relative_size = val_size / (train_size + val_size)
    train, val = train_test_split(
        train_val,
        test_size=val_relative_size,
        stratify=train_val['_valence_bin'],
        random_state=random_state
    )

    train = train.drop(columns=['_valence_bin'])
    val   = val.drop(columns=['_valence_bin'])
    test  = test.drop(columns=['_valence_bin'])

    print(f"Spotify splits → Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    print(f"  Train valence mean: {train[valence_col].mean():.3f}")
    print(f"  Val   valence mean: {val[valence_col].mean():.3f}")
    print(f"  Test  valence mean: {test[valence_col].mean():.3f}")

    return train, val, test


def get_bollywood_kfolds(df: pd.DataFrame, n_splits: int = 5,
                         valence_col: str = 'valence', random_state: int = 42):
    """
    K-Fold cross validation for small Bollywood dataset.
    
    Returns a list of (train_idx, test_idx) tuples.
    During training:
      - Each fold's train portion is used to train/fine-tune
      - Each fold's test portion is held out for evaluation
      - Bollywood never contributes to fitting any scaler or normalizer
        (those come from Spotify train only)
    
    WHY K=5?
    - Standard choice for ~200-sample datasets
    - Each test fold has ~47 samples — enough for meaningful metrics
    - Increasing K (e.g., 10) gives more training data per fold but
      smaller test sets and higher variance in fold metrics
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    folds = []
    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(df)):
        train_fold = df.iloc[train_idx]
        test_fold  = df.iloc[test_idx]
        folds.append((train_fold, test_fold))
        print(f"Fold {fold_idx + 1}: train={len(train_fold)}, test={len(test_fold)}, "
              f"test_mean_valence={test_fold[valence_col].mean():.3f}")

    return folds