"""
Experiment 1: Clean Baseline
==============================
Train and evaluate both models (EN wav2vec2 & ZH wav2vec2) on clean CASIA audio.
This establishes the upper-bound performance for each model.

Usage:
    python run_experiment1.py
"""

# CRITICAL: Set HF mirror before any other imports
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import json
import torch
from pathlib import Path

from config import DEVICE, SEED, BATCH_SIZE, RESULTS_DIR, CHECKPOINT_DIR
from dataset import discover_casia_files, speaker_independent_split, get_dataloaders
from models import build_model, get_model_display_name
from trainer import train_model, evaluate, save_results, set_seed


def run_experiment1():
    """Run Experiment 1: Clean Baseline for both models."""
    set_seed(SEED)

    print("=" * 70)
    print("EXPERIMENT 1: Clean Baseline")
    print("=" * 70)

    # ---- Load Data ----
    samples = discover_casia_files()
    train_samples, test_samples = speaker_independent_split(samples)
    train_loader, test_loader = get_dataloaders(
        train_samples, test_samples, batch_size=BATCH_SIZE
    )

    all_results = {}

    # ---- Train & Evaluate Both Models ----
    for model_key in ["A", "B"]:
        model_display = get_model_display_name(model_key)
        print(f"\n{'#'*60}")
        print(f"# Model {model_key}: {model_display}")
        print(f"{'#'*60}")

        # Build model
        model = build_model(model_key)

        # Train
        model, history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=test_loader,
            model_name=f"exp1_model_{model_key}_clean",
        )

        # Final evaluation on test set
        criterion = torch.nn.CrossEntropyLoss()
        test_results = evaluate(model, test_loader, criterion, DEVICE)

        # Store results
        result_entry = {
            'model': model_display,
            'model_key': model_key,
            'condition': 'clean',
            'wa': float(test_results['wa']),
            'ua': float(test_results['ua']),
            'f1_weighted': float(test_results['f1_weighted']),
            'f1_macro': float(test_results['f1_macro']),
            'loss': float(test_results['loss']),
            'confusion_matrix': test_results['confusion_matrix'].tolist(),
            'classification_report': test_results['classification_report'],
            'training_history': history,
        }
        all_results[f"model_{model_key}"] = result_entry

        # Print summary
        print(f"\n{'─'*50}")
        print(f"Model {model_key} ({model_display}) — Clean Test Results:")
        print(f"  WA (Weighted Accuracy): {test_results['wa']:.4f}")
        print(f"  UA (Unweighted Accuracy): {test_results['ua']:.4f}")
        print(f"  F1 (Weighted): {test_results['f1_weighted']:.4f}")
        print(f"  F1 (Macro):    {test_results['f1_macro']:.4f}")
        print(f"{'─'*50}")

        # Save individual results
        save_results(result_entry, f"exp1_model_{model_key}_clean.json")

        # Free GPU memory
        del model
        torch.cuda.empty_cache()

    # Save combined results
    save_results(all_results, "exp1_clean_baseline_all.json")

    print("\n" + "=" * 70)
    print("EXPERIMENT 1 COMPLETE")
    print("=" * 70)

    return all_results


if __name__ == "__main__":
    results = run_experiment1()
