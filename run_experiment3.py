"""
Experiment 3: Noise Mitigation via Spectral Gating
====================================================
Apply noisereduce (spectral gating) to the noisy test sets from
Experiment 2 and evaluate whether accuracy recovers.

Usage:
    python run_experiment3.py
"""

# CRITICAL: Set HF mirror before any other imports
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
from pathlib import Path

from config import (
    DEVICE, SEED, BATCH_SIZE, SNR_LEVELS, NOISE_TYPES,
    RESULTS_DIR, CHECKPOINT_DIR
)
from dataset import (
    discover_casia_files, speaker_independent_split,
    CASIAEmotionDataset, collate_fn
)
from models import build_model, get_model_display_name
from noise import create_denoise_transform
from trainer import evaluate, save_results, set_seed


def run_experiment3():
    """Run Experiment 3: Noise Mitigation."""
    set_seed(SEED)

    print("=" * 70)
    print("EXPERIMENT 3: Noise Mitigation (Spectral Gating)")
    print("=" * 70)

    # ---- Load Data ----
    samples = discover_casia_files()
    _, test_samples = speaker_independent_split(samples)

    all_results = {}
    criterion = torch.nn.CrossEntropyLoss()

    # ---- Evaluate Both Models with Denoised Audio ----
    for model_key in ["A", "B"]:
        model_display = get_model_display_name(model_key)

        # Load the best checkpoint from Experiment 1
        checkpoint_path = CHECKPOINT_DIR / f"exp1_model_{model_key}_clean_best.pt"
        if not checkpoint_path.exists():
            print(f"[ERROR] Checkpoint not found: {checkpoint_path}")
            print(f"  Please run Experiment 1 first!")
            continue

        print(f"\n{'#'*60}")
        print(f"# Model {model_key}: {model_display}")
        print(f"{'#'*60}")

        # Build model and load weights
        model = build_model(model_key)
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        model_results = {}

        for noise_type in NOISE_TYPES:
            for snr_db in SNR_LEVELS:
                condition = f"{noise_type}_snr{snr_db}_denoised"
                print(f"\n  Testing: {noise_type} noise @ SNR={snr_db} dB "
                      f"+ spectral gating ...")

                # Create transform: inject noise → apply noise reduction
                transform = create_denoise_transform(noise_type, snr_db)
                denoised_dataset = CASIAEmotionDataset(
                    test_samples, transform=transform
                )
                denoised_loader = torch.utils.data.DataLoader(
                    denoised_dataset,
                    batch_size=BATCH_SIZE,
                    shuffle=False,
                    num_workers=0,
                    collate_fn=collate_fn,
                    pin_memory=True,
                )

                # Evaluate
                test_results = evaluate(model, denoised_loader, criterion, DEVICE)

                result_entry = {
                    'model': model_display,
                    'model_key': model_key,
                    'noise_type': noise_type,
                    'snr_db': snr_db,
                    'condition': condition,
                    'mitigation': 'spectral_gating',
                    'wa': float(test_results['wa']),
                    'ua': float(test_results['ua']),
                    'f1_weighted': float(test_results['f1_weighted']),
                    'f1_macro': float(test_results['f1_macro']),
                    'loss': float(test_results['loss']),
                    'confusion_matrix': test_results['confusion_matrix'].tolist(),
                    'classification_report': test_results['classification_report'],
                }
                model_results[condition] = result_entry

                print(f"    WA: {test_results['wa']:.4f} | "
                      f"UA: {test_results['ua']:.4f} | "
                      f"F1: {test_results['f1_macro']:.4f}")

                # Save individual result
                save_results(
                    result_entry,
                    f"exp3_model_{model_key}_{condition}.json"
                )

        all_results[f"model_{model_key}"] = model_results

        # Free GPU memory
        del model
        torch.cuda.empty_cache()

    # Save combined results
    save_results(all_results, "exp3_mitigation_all.json")

    print("\n" + "=" * 70)
    print("EXPERIMENT 3 COMPLETE")
    print("=" * 70)

    return all_results


if __name__ == "__main__":
    results = run_experiment3()
