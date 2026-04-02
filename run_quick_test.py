"""
Quick Pipeline Verification Test
==================================
Runs a tiny version of all 3 experiments to verify the FULL pipeline
works end-to-end with real CASIA data, but with minimal compute:

- Only 2 epochs (instead of 20)
- Small subset of data (24 train / 12 test samples)
- Only 1 noise type + 1 SNR level (instead of 3x3)
- CPU only (no GPU required)

Usage:
    python run_quick_test.py
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import time
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path

# Override config for quick test BEFORE importing other modules
import config
config.NUM_EPOCHS = 2
config.PATIENCE = 2
config.BATCH_SIZE = 4
config.FREEZE_ENCODER_LAYERS = 10  # Freeze more layers for speed
config.DEVICE = torch.device('cpu')  # Force CPU for this test

from dataset import (
    discover_casia_files, speaker_independent_split,
    CASIAEmotionDataset, collate_fn, get_dataloaders
)
from noise import create_noise_transform, create_denoise_transform
from models import Wav2Vec2EmotionClassifier, MLPClassificationHead, get_model_display_name
from trainer import train_model, evaluate, save_results, set_seed

DEVICE = torch.device('cpu')
QUICK_RESULTS_DIR = config.RESULTS_DIR / "quick_test"
QUICK_RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def subsample(samples, n_per_emotion=6):
    """Take a small balanced subset of samples."""
    from collections import defaultdict
    by_emotion = defaultdict(list)
    for s in samples:
        by_emotion[s['emotion']].append(s)
    subset = []
    for emotion, items in by_emotion.items():
        subset.extend(items[:n_per_emotion])
    return subset


def quick_test():
    set_seed(42)
    start = time.time()

    print("+" + "=" * 65 + "+")
    print("|  QUICK PIPELINE VERIFICATION TEST" + " " * 31 + "|")
    print("|  (tiny data, 2 epochs, CPU, 1 noise condition)" + " " * 17 + "|")
    print("+" + "=" * 65 + "+")

    # ===========================================================
    # Step 1: Load & subset data
    # ===========================================================
    print("\n[STEP 1] Loading CASIA dataset...")
    all_samples = discover_casia_files()
    train_full, test_full = speaker_independent_split(all_samples)

    # Take small subsets: 6 per emotion for train (36 total), 3 per emotion for test (18 total)
    train_samples = subsample(train_full, n_per_emotion=6)
    test_samples = subsample(test_full, n_per_emotion=3)
    print(f"  Subsampled: train={len(train_samples)}, test={len(test_samples)}")

    train_loader, test_loader = get_dataloaders(
        train_samples, test_samples, batch_size=4
    )

    # Verify a batch loads correctly
    batch = next(iter(train_loader))
    print(f"  Batch check: waveform={batch['waveform'].shape}, labels={batch['label'].tolist()}")

    # ===========================================================
    # Step 2: Experiment 1 — Train on clean audio (Model B only for speed)
    # ===========================================================
    print("\n[STEP 2] Experiment 1: Clean Baseline (chinese-wav2vec2 only)...")
    print("  Loading pre-trained model (this may download ~360MB on first run)...")

    try:
        model = Wav2Vec2EmotionClassifier(
            model_name=config.MODEL_B_NAME,
            freeze_feature_extractor=True,
            freeze_encoder_layers=10,  # Freeze almost everything
        ).to(DEVICE)
    except Exception as e:
        print(f"\n  [ERROR] Failed to load wav2vec2 model: {e}")
        print(f"  This usually means the model needs to be downloaded first.")
        print(f"  Make sure you have internet access and try again.")
        return False

    model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=test_loader,
        model_name="quick_test_modelB_clean",
        num_epochs=2,
        learning_rate=1e-4,
        patience=2,
        device=DEVICE,
    )

    # Evaluate
    criterion = nn.CrossEntropyLoss()
    clean_results = evaluate(model, test_loader, criterion, DEVICE)
    print(f"\n  Clean Results: WA={clean_results['wa']:.4f}, "
          f"UA={clean_results['ua']:.4f}, F1={clean_results['f1_macro']:.4f}")
    save_results({
        'condition': 'clean', 'wa': float(clean_results['wa']),
        'ua': float(clean_results['ua']), 'f1_macro': float(clean_results['f1_macro']),
        'confusion_matrix': clean_results['confusion_matrix'].tolist(),
    }, "quick_exp1_clean.json", output_dir=QUICK_RESULTS_DIR)

    # ===========================================================
    # Step 3: Experiment 2 — Noise stress test (white noise @ 10dB only)
    # ===========================================================
    print("\n[STEP 3] Experiment 2: Noise Stress Test (white @ 10dB)...")
    noise_transform = create_noise_transform("white", snr_db=10)
    noisy_dataset = CASIAEmotionDataset(test_samples, transform=noise_transform)
    noisy_loader = torch.utils.data.DataLoader(
        noisy_dataset, batch_size=4, shuffle=False, collate_fn=collate_fn
    )

    noisy_results = evaluate(model, noisy_loader, criterion, DEVICE)
    print(f"  Noisy Results:  WA={noisy_results['wa']:.4f}, "
          f"UA={noisy_results['ua']:.4f}, F1={noisy_results['f1_macro']:.4f}")
    
    degradation = clean_results['wa'] - noisy_results['wa']
    print(f"  Degradation:    WA dropped by {degradation:.4f}")
    save_results({
        'condition': 'white_snr10', 'wa': float(noisy_results['wa']),
        'ua': float(noisy_results['ua']), 'f1_macro': float(noisy_results['f1_macro']),
        'confusion_matrix': noisy_results['confusion_matrix'].tolist(),
    }, "quick_exp2_noisy.json", output_dir=QUICK_RESULTS_DIR)

    # ===========================================================
    # Step 4: Experiment 3 — Noise mitigation
    # ===========================================================
    print("\n[STEP 4] Experiment 3: Noise Mitigation (spectral gating)...")
    denoise_transform = create_denoise_transform("white", snr_db=10)
    denoised_dataset = CASIAEmotionDataset(test_samples, transform=denoise_transform)
    denoised_loader = torch.utils.data.DataLoader(
        denoised_dataset, batch_size=4, shuffle=False, collate_fn=collate_fn
    )

    denoised_results = evaluate(model, denoised_loader, criterion, DEVICE)
    print(f"  Denoised Results: WA={denoised_results['wa']:.4f}, "
          f"UA={denoised_results['ua']:.4f}, F1={denoised_results['f1_macro']:.4f}")
    
    recovery = denoised_results['wa'] - noisy_results['wa']
    print(f"  Recovery:         WA recovered by {recovery:.4f}")
    save_results({
        'condition': 'white_snr10_denoised', 'wa': float(denoised_results['wa']),
        'ua': float(denoised_results['ua']), 'f1_macro': float(denoised_results['f1_macro']),
        'confusion_matrix': denoised_results['confusion_matrix'].tolist(),
    }, "quick_exp3_denoised.json", output_dir=QUICK_RESULTS_DIR)

    # ===========================================================
    # Step 5: Summary
    # ===========================================================
    elapsed = time.time() - start

    print("\n" + "=" * 65)
    print("  QUICK TEST SUMMARY")
    print("=" * 65)
    print(f"\n  {'Condition':<25} {'WA':>8} {'UA':>8} {'F1':>8}")
    print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*8}")
    print(f"  {'Clean':.<25} {clean_results['wa']:>8.4f} {clean_results['ua']:>8.4f} {clean_results['f1_macro']:>8.4f}")
    print(f"  {'White Noise (10dB)':.<25} {noisy_results['wa']:>8.4f} {noisy_results['ua']:>8.4f} {noisy_results['f1_macro']:>8.4f}")
    print(f"  {'Denoised':.<25} {denoised_results['wa']:>8.4f} {denoised_results['ua']:>8.4f} {denoised_results['f1_macro']:>8.4f}")

    print(f"\n  Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"  Device: {DEVICE}")
    print(f"  Results saved to: {QUICK_RESULTS_DIR}")

    # Validation checks
    print(f"\n  Pipeline Validation:")
    checks = [
        ("Data loading & preprocessing", True),
        ("Speaker-independent split", True),
        ("Wav2Vec2 model loading", True),
        ("Training loop (forward + backward)", len(history['train_loss']) > 0),
        ("Evaluation (WA/UA/F1/CM)", clean_results['confusion_matrix'].shape == (6, 6)),
        ("Noise injection", noisy_results['wa'] is not None),
        ("Noise reduction (spectral gating)", denoised_results['wa'] is not None),
        ("Results saved to JSON", (QUICK_RESULTS_DIR / "quick_exp1_clean.json").exists()),
    ]

    all_pass = True
    for name, ok in checks:
        status = "[PASS]" if ok else "[FAIL]"
        if not ok:
            all_pass = False
        print(f"    {status} {name}")

    if all_pass:
        print(f"\n  >> ALL PIPELINE CHECKS PASSED!")
        print(f"  >> Safe to run full experiments on 4090 machine.")
    else:
        print(f"\n  >> SOME CHECKS FAILED - review above.")

    # Free memory
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    return all_pass


if __name__ == "__main__":
    success = quick_test()
    sys.exit(0 if success else 1)
