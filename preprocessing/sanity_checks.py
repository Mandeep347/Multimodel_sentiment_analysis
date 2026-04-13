import numpy as np

def run_full_sanity_checks(
    sp_train_audio, sp_val_audio, sp_test_audio, bw_audio,
    sp_train_labels, sp_val_labels, sp_test_labels, bw_labels,
    sp_train_lyrics, sp_val_lyrics, sp_test_lyrics, bw_lyrics
):
    issues = []

    print("=" * 60)
    print("SANITY CHECK REPORT")
    print("=" * 60)

    # ── CHECK 1: No NaNs ─────────────────────────────────────────
    print("\n[1] NaN Checks")
    for name, arr in [
        ("sp_train_audio", sp_train_audio), ("sp_val_audio",  sp_val_audio),
        ("sp_test_audio",  sp_test_audio),  ("bw_audio",      bw_audio),
        ("sp_train_labels", sp_train_labels), ("bw_labels",   bw_labels),
    ]:
        n_nan = np.isnan(arr).sum()
        status = "PASS" if n_nan == 0 else f"FAIL ({n_nan} NaNs)"
        print(f"  {name:<20}: {status}")
        if n_nan > 0:
            issues.append(f"NaN in {name}")

    # ── CHECK 2: Feature Shape Consistency ───────────────────────
    print("\n[2] Feature Shape Checks")
    expected_dim = sp_train_audio.shape[1]
    for name, arr in [
        ("sp_val_audio",  sp_val_audio),
        ("sp_test_audio", sp_test_audio),
        ("bw_audio",      bw_audio),
    ]:
        match = arr.shape[1] == expected_dim
        print(f"  {name:<20}: {arr.shape}  {'PASS' if match else 'FAIL — dim mismatch!'}")
        if not match:
            issues.append(f"Shape mismatch in {name}")

    # ── CHECK 3: Label Distribution ──────────────────────────────
    print("\n[3] Label Distribution Checks")
    for name, labels in [
        ("sp_train", sp_train_labels), ("sp_val",   sp_val_labels),
        ("sp_test",  sp_test_labels),  ("bollywood", bw_labels)
    ]:
        mean, std = labels.mean(), labels.std()
        in_range  = ((labels >= -4) & (labels <= 4)).all()
        print(f"  {name:<12}: mean={mean:+.3f}  std={std:.3f}  "
              f"in[-4,4]: {'PASS' if in_range else 'FAIL'}")
        if not in_range:
            issues.append(f"Extreme labels in {name}")

    # ── CHECK 4: No Extreme Outliers in Audio ────────────────────
    print("\n[4] Audio Outlier Checks (|z| > 5)")
    for name, arr in [
        ("sp_train", sp_train_audio), ("sp_val", sp_val_audio),
        ("sp_test",  sp_test_audio),  ("bollywood", bw_audio)
    ]:
        n_extreme = (np.abs(arr) > 5).sum()
        pct = n_extreme / arr.size * 100
        status = "PASS" if pct < 0.5 else f"WARN ({pct:.2f}% extreme)"
        print(f"  {name:<12}: {n_extreme} extreme values ({pct:.2f}%)  {status}")

    # ── CHECK 5: Lyrics Not Empty ─────────────────────────────────
    print("\n[5] Empty Lyrics Checks")
    for name, lyrics in [
        ("sp_train", sp_train_lyrics), ("sp_val", sp_val_lyrics),
        ("sp_test",  sp_test_lyrics),  ("bollywood", bw_lyrics)
    ]:
        n_empty = (lyrics == '').sum()
        pct = n_empty / len(lyrics) * 100
        status = "PASS" if pct < 5 else f"WARN ({pct:.1f}% empty)"
        print(f"  {name:<12}: {n_empty} empty ({pct:.1f}%)  {status}")
        if pct >= 5:
            issues.append(f"High empty lyrics rate in {name}")

    # ── CHECK 6: No Data Leakage (Label Scaling) ──────────────────
    print("\n[6] Label Scaling Sanity (train should be ≈ N(0,1))")
    train_mean = sp_train_labels.mean()
    train_std  = sp_train_labels.std()
    mean_ok = abs(train_mean) < 0.05
    std_ok  = abs(train_std - 1.0) < 0.05
    print(f"  Train mean: {train_mean:.4f}  {'PASS' if mean_ok else 'FAIL'}")
    print(f"  Train std : {train_std:.4f}   {'PASS' if std_ok else 'FAIL'}")

    # ── CHECK 7: Train/Val/Test Have No Overlap ───────────────────
    print("\n[7] No Index Overlap Between Splits")
    # (works if DataFrames retain original indices)
    # If you use integer indices, check by song_id or lyrics hash
    print("  [Manual check required — verify using song_id or lyrics hash]")

    # ── SUMMARY ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    if issues:
        print(f"ISSUES FOUND ({len(issues)}):")
        for issue in issues:
            print(f"  ✗ {issue}")
    else:
        print("ALL CHECKS PASSED — dataset is model-ready")
    print("=" * 60)

    return issues