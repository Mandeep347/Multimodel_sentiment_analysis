# evaluate.py
import torch
import numpy as np
from scipy.stats import pearsonr

def evaluate(model, dataloader, device, label_normalizer):
    """
    Run inference on a dataloader and compute metrics.

    Returns dict with metrics on both z-scored and original (0-1) scale.
    """
    model.eval()
    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            audio_features = batch['audio_features'].to(device)
            domain         = batch['domain'].to(device)
            labels         = batch['label'].to(device)

            preds = model(input_ids, attention_mask, audio_features, domain)

            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    all_preds  = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    # ── Metrics on z-scored scale ──────────────────────────
    mae_z  = np.abs(all_preds - all_labels).mean()
    rmse_z = np.sqrt(((all_preds - all_labels) ** 2).mean())
    r_z, _ = pearsonr(all_preds, all_labels)

    # ── Inverse transform to original 0-1 scale ────────────
    mean = label_normalizer['mean']
    std  = label_normalizer['std']

    preds_orig  = (all_preds  * std) + mean
    labels_orig = (all_labels * std) + mean

    mae_orig  = np.abs(preds_orig - labels_orig).mean()
    rmse_orig = np.sqrt(((preds_orig - labels_orig) ** 2).mean())
    r_orig, _ = pearsonr(preds_orig, labels_orig)

    return {
        'mae_z'    : round(float(mae_z),   4),
        'rmse_z'   : round(float(rmse_z),  4),
        'pearson_z': round(float(r_z),     4),
        'mae'      : round(float(mae_orig),  4),
        'rmse'     : round(float(rmse_orig), 4),
        'pearson'  : round(float(r_orig),    4),
    }


def print_metrics(metrics: dict, split_name: str):
    print(f"\n  [{split_name}]")
    print(f"    MAE      (0-1 scale) : {metrics['mae']}")
    print(f"    RMSE     (0-1 scale) : {metrics['rmse']}")
    print(f"    Pearson  (0-1 scale) : {metrics['pearson']}")
    print(f"    MAE      (z-scored)  : {metrics['mae_z']}")
    print(f"    RMSE     (z-scored)  : {metrics['rmse_z']}")
    print(f"    Pearson  (z-scored)  : {metrics['pearson_z']}")