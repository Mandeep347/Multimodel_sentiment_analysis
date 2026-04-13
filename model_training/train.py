# train.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import joblib
import os
import json
from evaluate import evaluate, print_metrics
import config

def set_seed(seed=config.SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_optimizer(model):
    """
    Two parameter groups with different learning rates:
      - Text encoder : lr=1e-5 (fine-tuning pretrained weights)
      - Everything else: lr=1e-3 (training from scratch)

    During freeze phase, text encoder params have requires_grad=False
    so they won't appear in the optimizer's effective update — but
    we keep them in the group so unfreezing works without rebuilding
    the optimizer.
    """
    text_params  = list(model.text_encoder.parameters())
    other_params = (
        list(model.audio_projection.parameters()) +
        list(model.domain_embedding.parameters()) +
        list(model.fusion.parameters())
    )
    optimizer = torch.optim.AdamW([
        {'params': text_params,  'lr': config.TEXT_LR},
        {'params': other_params, 'lr': config.OTHER_LR}
    ], weight_decay=config.WEIGHT_DECAY)

    return optimizer


def train_spotify(model, train_loader, val_loader,
                  label_normalizer, device):
    """
    Full Spotify training loop with:
      - Frozen text encoder for first FREEZE_TEXT_EPOCHS epochs
      - Early stopping on validation MAE (0-1 scale)
      - Best model checkpoint saved
    """
    model.to(device)
    criterion = nn.HuberLoss(delta=1.0)
    # HuberLoss = MSE for small errors, MAE for large errors
    # More robust than pure MSELoss for occasional annotation outliers

    optimizer = get_optimizer(model)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2
    )

    # Freeze text encoder initially
    model.freeze_text_encoder()

    best_val_mae = float('inf')
    patience_counter = 0
    history = []

    print("\n" + "="*60)
    print("SPOTIFY TRAINING")
    print("="*60)

    for epoch in range(1, config.NUM_EPOCHS + 1):

        # Unfreeze text encoder after FREEZE_TEXT_EPOCHS
        if epoch == config.FREEZE_TEXT_EPOCHS + 1:
            model.unfreeze_text_encoder()

        # ── Training phase ─────────────────────────────────
        model.train()
        train_losses = []

        for batch in train_loader:
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            audio_features = batch['audio_features'].to(device)
            domain         = batch['domain'].to(device)
            labels         = batch['label'].to(device)

            optimizer.zero_grad()
            preds = model(input_ids, attention_mask, audio_features, domain)
            loss  = criterion(preds, labels)
            loss.backward()

            # Gradient clipping — prevents exploding gradients
            # especially important when text encoder is unfrozen
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            train_losses.append(loss.item())

        avg_train_loss = np.mean(train_losses)

        # ── Validation phase ───────────────────────────────
        val_metrics = evaluate(model, val_loader, device, label_normalizer)
        scheduler.step(val_metrics['mae'])

        # ── Logging ────────────────────────────────────────
        print(f"\nEpoch {epoch:02d}/{config.NUM_EPOCHS}")
        print(f"  Train Loss : {avg_train_loss:.4f}")
        print_metrics(val_metrics, "Validation")

        history.append({
            'epoch'     : epoch,
            'train_loss': avg_train_loss,
            **{f'val_{k}': v for k, v in val_metrics.items()}
        })

        # ── Early stopping + checkpointing ─────────────────
        if val_metrics['mae'] < best_val_mae:
            best_val_mae = val_metrics['mae']
            patience_counter = 0
            torch.save(
                model.state_dict(),
                os.path.join(config.MODEL_SAVE_DIR, 'best_model.pt')
            )
            print(f"  ✓ New best val MAE: {best_val_mae:.4f} — model saved")
        else:
            patience_counter += 1
            print(f"  No improvement. Patience: {patience_counter}/{config.PATIENCE}")
            if patience_counter >= config.PATIENCE:
                print(f"\nEarly stopping at epoch {epoch}.")
                break

    # Save training history
    with open(os.path.join(config.MODEL_SAVE_DIR, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\nBest Validation MAE: {best_val_mae:.4f}")
    return history


def evaluate_bollywood_kfold(model_class, bw_df, bw_audio,
                              bw_labels, bw_folds,
                              label_normalizer, tokenizer, device):
    """
    K-Fold evaluation on Bollywood dataset.

    For each fold:
      - Load best Spotify-trained weights (trained model is the starting point)
      - Fine-tune on Bollywood train fold (small, fast)
      - Evaluate on Bollywood test fold
    Average metrics across all 5 folds.
    """
    from dataset import ValenceDataset

    fold_metrics = []

    print("\n" + "="*60)
    print("BOLLYWOOD K-FOLD EVALUATION")
    print("="*60)

    for fold_idx, (train_idx, test_idx) in enumerate(bw_folds):
        print(f"\n── Fold {fold_idx + 1}/{config.BW_N_FOLDS} ──")

        # ── ADD THIS BLOCK RIGHT HERE ────────────────────────────────
        train_idx = np.array(train_idx).flatten()
        test_idx  = np.array(test_idx).flatten()

        if np.issubdtype(train_idx.dtype, np.integer):
            train_df  = bw_df.iloc[train_idx].reset_index(drop=True)
            test_df   = bw_df.iloc[test_idx].reset_index(drop=True)
            train_pos = train_idx
            test_pos  = test_idx
        else:
            train_df  = bw_df.loc[train_idx].reset_index(drop=True)
            test_df   = bw_df.loc[test_idx].reset_index(drop=True)
            train_pos = bw_df.index.get_indexer(train_idx)
            test_pos  = bw_df.index.get_indexer(test_idx)
        # ── END OF ADDED BLOCK ───────────────────────────────────────

        # Load fresh model from best Spotify checkpoint each fold
        fold_model = model_class()
        fold_model.load_state_dict(
            torch.load(
                os.path.join(config.MODEL_SAVE_DIR, 'best_model.pt'),
                map_location=device
            )
        )
        fold_model.to(device)

        # Build fold datasets
        train_audio = bw_audio[train_pos]
        test_audio  = bw_audio[test_pos]
        train_lbls  = bw_labels[train_pos]
        test_lbls   = bw_labels[test_pos]

        train_ds = ValenceDataset(train_df, train_audio, train_lbls, tokenizer)
        test_ds  = ValenceDataset(test_df,  test_audio,  test_lbls,  tokenizer)

        train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE,
                                  shuffle=True)
        test_loader  = DataLoader(test_ds,  batch_size=config.BATCH_SIZE,
                                  shuffle=False)

        # Fine-tune on Bollywood train fold
        # Unfreeze everything — small dataset needs full gradient flow
        fold_model.unfreeze_text_encoder()
        fold_optimizer = torch.optim.AdamW(
            fold_model.parameters(),
            lr=config.TEXT_LR,          # conservative LR for fine-tuning
            weight_decay=config.WEIGHT_DECAY
        )
        criterion = nn.HuberLoss(delta=1.0)

        # Fine-tune for 5 epochs (small dataset — more risks overfitting)
        fold_model.train()
        for ft_epoch in range(5):
            epoch_losses = []
            for batch in train_loader:
                fold_optimizer.zero_grad()
                preds = fold_model(
                    batch['input_ids'].to(device),
                    batch['attention_mask'].to(device),
                    batch['audio_features'].to(device),
                    batch['domain'].to(device)
                )
                loss = criterion(preds, batch['label'].to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    fold_model.parameters(), max_norm=1.0
                )
                fold_optimizer.step()
                epoch_losses.append(loss.item())
            print(f"  FT Epoch {ft_epoch+1}/5 — loss: {np.mean(epoch_losses):.4f}")

        # Evaluate on test fold
        metrics = evaluate(fold_model, test_loader, device, label_normalizer)
        print_metrics(metrics, f"Fold {fold_idx+1} Test")
        fold_metrics.append(metrics)

    # Average across folds
    avg_metrics = {
        k: round(float(np.mean([m[k] for m in fold_metrics])), 4)
        for k in fold_metrics[0].keys()
    }
    std_metrics = {
        k: round(float(np.std([m[k] for m in fold_metrics])), 4)
        for k in fold_metrics[0].keys()
    }

    print("\n" + "="*60)
    print("BOLLYWOOD K-FOLD AVERAGE RESULTS")
    print("="*60)
    for k in ['mae', 'rmse', 'pearson']:
        print(f"  {k:<10}: {avg_metrics[k]:.4f} ± {std_metrics[k]:.4f}")

    return avg_metrics, std_metrics, fold_metrics