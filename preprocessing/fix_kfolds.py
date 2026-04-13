# fix_kfolds.py
# Also run from preprocessing/ folder
# python fix_kfolds.py

import joblib
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUTPUT_DIR = "pipeline_outputs"

bw_folds = joblib.load(os.path.join(OUTPUT_DIR, "bw_kfolds.pkl"))

# Re-save as list of (train_indices, test_indices) numpy arrays
# instead of (train_df, test_df) DataFrames
clean_folds = []
for fold_idx, (train_df, test_df) in enumerate(bw_folds):
    train_idx = train_df.index.to_numpy()
    test_idx  = test_df.index.to_numpy()
    clean_folds.append((train_idx, test_idx))
    print(f"Fold {fold_idx+1}: train={len(train_idx)}, test={len(test_idx)}")

joblib.dump(clean_folds, os.path.join(OUTPUT_DIR, "bw_kfolds.pkl"))
print("\nRe-saved bw_kfolds.pkl as list of (train_idx, test_idx) numpy arrays.")
print("Portable — no DataFrame or class dependencies.")