# run.py — entry point, run this to start training
# python run.py

import torch
import numpy as np
import pandas as pd
import joblib
import os
import sys

import config
from dataset import ValenceDataset, build_tokenizer
from model import MultimodalValenceModel
from train import set_seed, train_spotify, evaluate_bollywood_kfold
from evaluate import evaluate, print_metrics
from torch.utils.data import DataLoader

os.makedirs(config.MODEL_SAVE_DIR, exist_ok=True)

def main():
    set_seed(config.SEED)

    # ── Device ─────────────────────────────────────────────
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ── Load artifacts ─────────────────────────────────────
    print("\nLoading artifacts...")
    label_normalizer = joblib.load(
        os.path.join(config.OUTPUT_DIR, "label_normalizer.pkl")
    )
    bw_folds = joblib.load(
        os.path.join(config.OUTPUT_DIR, "bw_kfolds.pkl")
    )
    print(f"  Label normalizer: mean={label_normalizer['mean']:.4f}, "
          f"std={label_normalizer['std']:.4f}")
    print(f"  Bollywood folds : {len(bw_folds)}")

    # ── Inspect and clean fold indices ─────────────────────
    # Regenerate clean integer folds regardless of how they were saved
    print("\nValidating fold indices...")
    bw_df_temp = pd.read_parquet(
        os.path.join(config.OUTPUT_DIR, "bw_processed.parquet")
    ).reset_index(drop=True)
    n_bw = len(bw_df_temp)

    clean_folds = []
    for i, fold in enumerate(bw_folds):
        train_idx, test_idx = fold
        train_idx = np.array(train_idx).flatten()
        test_idx  = np.array(test_idx).flatten()

        # If indices are not integers (e.g. row contents / strings),
        # regenerate them using KFold positionally
        if not np.issubdtype(train_idx.dtype, np.integer) or train_idx.max() >= n_bw:
            print(f"  Fold {i+1}: indices are non-integer or out of bounds — "
                  f"will regenerate all folds from scratch.")
            from sklearn.model_selection import KFold
            kf = KFold(n_splits=len(bw_folds), shuffle=True, random_state=42)
            clean_folds = [
                (tr.astype(np.int32), te.astype(np.int32))
                for tr, te in kf.split(np.arange(n_bw))
            ]
            print(f"  Regenerated {len(clean_folds)} clean folds.")
            break
        else:
            train_idx = train_idx.astype(np.int32)
            test_idx  = test_idx.astype(np.int32)
            clean_folds.append((train_idx, test_idx))

    # Verify
    for i, (tr, te) in enumerate(clean_folds):
        print(f"  Fold {i+1}: train={len(tr)}, test={len(te)}, "
              f"max_train_idx={tr.max()}, max_test_idx={te.max()}")

    bw_folds = clean_folds
    del bw_df_temp

    # ── Load data ──────────────────────────────────────────
    print("\nLoading data...")
    sp_train_df = pd.read_parquet(os.path.join(config.OUTPUT_DIR, "sp_train.parquet"))
    sp_val_df   = pd.read_parquet(os.path.join(config.OUTPUT_DIR, "sp_val.parquet"))
    sp_test_df  = pd.read_parquet(os.path.join(config.OUTPUT_DIR, "sp_test.parquet"))
    bw_df       = pd.read_parquet(
        os.path.join(config.OUTPUT_DIR, "bw_processed.parquet")
    ).reset_index(drop=True)   # ← always reset to integer index

    sp_train_audio = np.load(os.path.join(config.OUTPUT_DIR, "sp_train_audio.npy"))
    sp_val_audio   = np.load(os.path.join(config.OUTPUT_DIR, "sp_val_audio.npy"))
    sp_test_audio  = np.load(os.path.join(config.OUTPUT_DIR, "sp_test_audio.npy"))
    bw_audio       = np.load(os.path.join(config.OUTPUT_DIR, "bw_audio.npy"))

    sp_train_labels = np.load(os.path.join(config.OUTPUT_DIR, "sp_train_labels.npy"))
    sp_val_labels   = np.load(os.path.join(config.OUTPUT_DIR, "sp_val_labels.npy"))
    sp_test_labels  = np.load(os.path.join(config.OUTPUT_DIR, "sp_test_labels.npy"))
    bw_labels       = np.load(os.path.join(config.OUTPUT_DIR, "bw_labels.npy"))

    print(f"  Spotify  train/val/test: "
          f"{len(sp_train_df)}/{len(sp_val_df)}/{len(sp_test_df)}")
    print(f"  Bollywood              : {len(bw_df)}")

    # ── Tokenizer ──────────────────────────────────────────
    tokenizer = build_tokenizer()

    # ── Build Datasets ─────────────────────────────────────
    print("\nBuilding datasets...")
    train_ds = ValenceDataset(sp_train_df, sp_train_audio, sp_train_labels, tokenizer)
    val_ds   = ValenceDataset(sp_val_df,   sp_val_audio,   sp_val_labels,   tokenizer)
    test_ds  = ValenceDataset(sp_test_df,  sp_test_audio,  sp_test_labels,  tokenizer)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE,
                              shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=config.BATCH_SIZE,
                              shuffle=False, num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=config.BATCH_SIZE,
                              shuffle=False, num_workers=0, pin_memory=True)

    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches  : {len(val_loader)}")
    print(f"  Test batches : {len(test_loader)}")

    # ── Build Model ────────────────────────────────────────
    print("\nBuilding model...")
    model = MultimodalValenceModel()
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters()
                           if p.requires_grad)
    print(f"  Total params    : {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")

    # ── Checkpoint check — skip Spotify training if already done ──
    checkpoint_path = os.path.join(config.MODEL_SAVE_DIR, 'best_model.pt')

    if os.path.exists(checkpoint_path):
        print(f"\n✓ Checkpoint found at {checkpoint_path}")
        print("  Skipping Spotify training.\n")
    else:
        print("\nNo checkpoint found — starting Spotify training.")
        # ── Train on Spotify ───────────────────────────────
        history = train_spotify(
            model, train_loader, val_loader,
            label_normalizer, device
        )

    # ── Load best checkpoint (whether just trained or pre-existing) ──
    print("\nLoading best model weights...")
    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=device
        )
    )
    model.to(device)

    # ── Evaluate on Spotify Test ───────────────────────────
    # print("\n" + "="*60)
    # print("SPOTIFY TEST SET EVALUATION")
    # print("="*60)
    # test_metrics = evaluate(model, test_loader, device, label_normalizer)
    # print_metrics(test_metrics, "Spotify Test")

    # ── Bollywood K-Fold ───────────────────────────────────
    avg_metrics, std_metrics, fold_metrics = evaluate_bollywood_kfold(
        model_class=MultimodalValenceModel,
        bw_df=bw_df,
        bw_audio=bw_audio,
        bw_labels=bw_labels,
        bw_folds=bw_folds,          # now guaranteed clean integer folds
        label_normalizer=label_normalizer,
        tokenizer=tokenizer,
        device=device
    )

    # ── Final Summary ──────────────────────────────────────
    print("\n" + "="*60)
    print("FINAL RESULTS SUMMARY")
    print("="*60)
    # print("\nSpotify Test:")
    # for k in ['mae', 'rmse', 'pearson']:
    #     print(f"  {k:<10}: {test_metrics[k]:.4f}")
    print("\nBollywood K-Fold Average:")
    for k in ['mae', 'rmse', 'pearson']:
        print(f"  {k:<10}: {avg_metrics[k]:.4f} ± {std_metrics[k]:.4f}")

if __name__ == "__main__":
    main()