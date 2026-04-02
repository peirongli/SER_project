"""
Visualization & Results Analysis
==================================
Generates publication-quality figures and tables:
1. Performance comparison table
2. Degradation curves (Accuracy vs. SNR)
3. Confusion matrices (clean vs. noisy)
4. Training curves
5. Per-emotion analysis bar charts
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional

from config import (
    RESULTS_DIR, FIGURES_DIR, EMOTIONS, IDX_TO_EMOTION,
    SNR_LEVELS, NOISE_TYPES, NUM_CLASSES
)
from models import get_model_display_name

# ---- Plot Style ----
matplotlib.rcParams.update({
    'font.size': 12,
    'figure.figsize': (10, 6),
    'figure.dpi': 150,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})
sns.set_style("whitegrid")


# ============================================================
# 1. Performance Summary Table
# ============================================================
def generate_performance_table(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """
    Compile all experiment results into a summary DataFrame.

    Columns: Model, Condition, Noise Type, SNR(dB), WA, UA, F1(Weighted), F1(Macro)
    """
    rows = []

    # Experiment 1: Clean baselines
    for model_key in ["A", "B"]:
        fpath = results_dir / f"exp1_model_{model_key}_clean.json"
        if fpath.exists():
            with open(fpath) as f:
                data = json.load(f)
            rows.append({
                'Model': get_model_display_name(model_key),
                'Condition': 'Clean',
                'Noise Type': '-',
                'SNR (dB)': '∞',
                'WA': data['wa'],
                'UA': data['ua'],
                'F1 (Weighted)': data['f1_weighted'],
                'F1 (Macro)': data['f1_macro'],
            })

    # Experiment 2: Noisy conditions
    for model_key in ["A", "B"]:
        for noise_type in NOISE_TYPES:
            for snr in SNR_LEVELS:
                condition = f"{noise_type}_snr{snr}"
                fpath = results_dir / f"exp2_model_{model_key}_{condition}.json"
                if fpath.exists():
                    with open(fpath) as f:
                        data = json.load(f)
                    rows.append({
                        'Model': get_model_display_name(model_key),
                        'Condition': f'{noise_type.capitalize()} Noise',
                        'Noise Type': noise_type,
                        'SNR (dB)': snr,
                        'WA': data['wa'],
                        'UA': data['ua'],
                        'F1 (Weighted)': data['f1_weighted'],
                        'F1 (Macro)': data['f1_macro'],
                    })

    # Experiment 3: Denoised conditions
    for model_key in ["A", "B"]:
        for noise_type in NOISE_TYPES:
            for snr in SNR_LEVELS:
                condition = f"{noise_type}_snr{snr}_denoised"
                fpath = results_dir / f"exp3_model_{model_key}_{condition}.json"
                if fpath.exists():
                    with open(fpath) as f:
                        data = json.load(f)
                    rows.append({
                        'Model': get_model_display_name(model_key),
                        'Condition': f'{noise_type.capitalize()} + Denoised',
                        'Noise Type': noise_type,
                        'SNR (dB)': snr,
                        'WA': data['wa'],
                        'UA': data['ua'],
                        'F1 (Weighted)': data['f1_weighted'],
                        'F1 (Macro)': data['f1_macro'],
                    })

    df = pd.DataFrame(rows)

    # Save to CSV
    csv_path = results_dir / "performance_summary.csv"
    df.to_csv(csv_path, index=False, float_format='%.4f')
    print(f"[INFO] Performance table saved to {csv_path}")

    # Also print a nicely formatted table
    print("\n" + "=" * 90)
    print("PERFORMANCE SUMMARY TABLE")
    print("=" * 90)
    print(df.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print()

    return df


# ============================================================
# 2. Degradation Curves (Accuracy vs. SNR)
# ============================================================
def plot_degradation_curves(
    results_dir: Path = RESULTS_DIR,
    output_dir: Path = FIGURES_DIR,
    metric: str = 'wa',
    metric_label: str = 'Weighted Accuracy (WA)',
):
    """
    Plot how accuracy degrades as SNR decreases.
    One subplot per noise type, two lines per subplot (Model A vs. B).
    Includes clean baseline and denoised results.
    """
    fig, axes = plt.subplots(1, len(NOISE_TYPES), figsize=(6 * len(NOISE_TYPES), 5),
                              sharey=True)
    if len(NOISE_TYPES) == 1:
        axes = [axes]

    colors = {'A': '#2196F3', 'B': '#F44336'}  # Blue for EN, Red for ZH
    markers = {'A': 'o', 'B': 's'}

    for ax_idx, noise_type in enumerate(NOISE_TYPES):
        ax = axes[ax_idx]
        ax.set_title(f'{noise_type.capitalize()} Noise', fontsize=14, fontweight='bold')

        for model_key in ["A", "B"]:
            model_name = get_model_display_name(model_key)
            color = colors[model_key]
            marker = markers[model_key]

            # Collect data points: SNR → metric
            snr_values = []
            metric_values = []
            denoised_values = []

            # Clean baseline (SNR = infinity, plot at 30 for visualization)
            clean_path = results_dir / f"exp1_model_{model_key}_clean.json"
            if clean_path.exists():
                with open(clean_path) as f:
                    clean_data = json.load(f)
                snr_values.append(30)  # Represent "clean" as 30dB
                metric_values.append(clean_data[metric])

            # Noisy results
            for snr in sorted(SNR_LEVELS, reverse=True):
                noisy_path = results_dir / f"exp2_model_{model_key}_{noise_type}_snr{snr}.json"
                if noisy_path.exists():
                    with open(noisy_path) as f:
                        noisy_data = json.load(f)
                    snr_values.append(snr)
                    metric_values.append(noisy_data[metric])

                # Denoised results
                denoised_path = results_dir / f"exp3_model_{model_key}_{noise_type}_snr{snr}_denoised.json"
                if denoised_path.exists():
                    with open(denoised_path) as f:
                        denoised_data = json.load(f)
                    denoised_values.append((snr, denoised_data[metric]))

            # Plot noisy curve
            if snr_values:
                ax.plot(snr_values, metric_values,
                        color=color, marker=marker, linewidth=2,
                        label=f'{model_name} (Noisy)', markersize=8)

            # Plot denoised curve (dashed)
            if denoised_values:
                d_snrs, d_vals = zip(*denoised_values)
                ax.plot(d_snrs, d_vals,
                        color=color, marker=marker, linewidth=2,
                        linestyle='--', alpha=0.7,
                        label=f'{model_name} (Denoised)', markersize=6)

        ax.set_xlabel('SNR (dB)', fontsize=12)
        if ax_idx == 0:
            ax.set_ylabel(metric_label, fontsize=12)
        ax.set_xticks([0, 10, 20, 30])
        ax.set_xticklabels(['0', '10', '20', 'Clean'])
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=9, loc='lower right')
        ax.grid(True, alpha=0.3)

    plt.suptitle(f'{metric_label} Degradation Under Noise',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    save_path = output_dir / f"degradation_curve_{metric}.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[INFO] Degradation curve saved to {save_path}")


# ============================================================
# 3. Confusion Matrices
# ============================================================
def plot_confusion_matrices(
    results_dir: Path = RESULTS_DIR,
    output_dir: Path = FIGURES_DIR,
    conditions: Optional[List[str]] = None,
):
    """
    Plot confusion matrices side-by-side.
    Default: Clean vs. 0dB White Noise for both models.
    """
    if conditions is None:
        conditions = [
            ("exp1_model_{key}_clean.json", "Clean"),
            ("exp2_model_{key}_white_snr0.json", "White Noise (0 dB)"),
        ]

    for model_key in ["A", "B"]:
        model_name = get_model_display_name(model_key)
        n_conds = len(conditions)
        fig, axes = plt.subplots(1, n_conds, figsize=(6 * n_conds, 5))
        if n_conds == 1:
            axes = [axes]

        fig.suptitle(f'Confusion Matrices — {model_name}',
                     fontsize=14, fontweight='bold')

        for i, (fname_template, label) in enumerate(conditions):
            fname = fname_template.format(key=model_key)
            fpath = results_dir / fname
            ax = axes[i]

            if not fpath.exists():
                ax.text(0.5, 0.5, f'No data:\n{fname}',
                        ha='center', va='center', transform=ax.transAxes)
                ax.set_title(label)
                continue

            with open(fpath) as f:
                data = json.load(f)

            cm = np.array(data['confusion_matrix'])
            emotion_labels = [e.capitalize() for e in EMOTIONS]

            # Normalize by row (true class)
            cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
            cm_norm = np.nan_to_num(cm_norm)

            sns.heatmap(
                cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=emotion_labels,
                yticklabels=emotion_labels,
                vmin=0, vmax=1, ax=ax,
                cbar_kws={'shrink': 0.8}
            )
            ax.set_title(label, fontsize=12)
            ax.set_ylabel('True Label')
            ax.set_xlabel('Predicted Label')

        plt.tight_layout()
        save_path = output_dir / f"confusion_matrix_model_{model_key}.png"
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"[INFO] Confusion matrices saved to {save_path}")


# ============================================================
# 4. Training Curves
# ============================================================
def plot_training_curves(
    results_dir: Path = RESULTS_DIR,
    output_dir: Path = FIGURES_DIR,
):
    """Plot training loss and validation metrics over epochs."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for model_key in ["A", "B"]:
        fpath = results_dir / f"exp1_model_{model_key}_clean.json"
        if not fpath.exists():
            continue

        with open(fpath) as f:
            data = json.load(f)
        history = data.get('training_history', {})

        if not history:
            continue

        model_name = get_model_display_name(model_key)
        color = '#2196F3' if model_key == 'A' else '#F44336'
        epochs = range(1, len(history['train_loss']) + 1)

        # Loss
        axes[0].plot(epochs, history['train_loss'], color=color,
                     linestyle='-', label=f'{model_name} (Train)')
        axes[0].plot(epochs, history['val_loss'], color=color,
                     linestyle='--', label=f'{model_name} (Val)')

        # Accuracy (WA)
        axes[1].plot(epochs, history['val_wa'], color=color,
                     marker='.', label=f'{model_name}')

        # F1 (Macro)
        axes[2].plot(epochs, history['val_f1'], color=color,
                     marker='.', label=f'{model_name}')

    axes[0].set_title('Loss', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()

    axes[1].set_title('Weighted Accuracy (WA)', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('WA')
    axes[1].legend()

    axes[2].set_title('Macro F1 Score', fontsize=13, fontweight='bold')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('F1')
    axes[2].legend()

    plt.suptitle('Training Curves — Clean Baseline (Experiment 1)',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_path = output_dir / "training_curves.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[INFO] Training curves saved to {save_path}")


# ============================================================
# 5. Per-Emotion Analysis
# ============================================================
def plot_per_emotion_comparison(
    results_dir: Path = RESULTS_DIR,
    output_dir: Path = FIGURES_DIR,
):
    """
    Bar chart comparing per-emotion F1 scores between:
    - Clean condition
    - 0 dB White Noise condition
    For both models, side by side.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    conditions = [
        ("exp1_model_{key}_clean.json", "Clean"),
        ("exp2_model_{key}_white_snr0.json", "White (0dB)"),
    ]
    bar_colors = ['#4CAF50', '#FF9800']
    emotion_labels = [e.capitalize() for e in EMOTIONS]
    x = np.arange(len(EMOTIONS))
    width = 0.35

    for ax_idx, model_key in enumerate(["A", "B"]):
        ax = axes[ax_idx]
        model_name = get_model_display_name(model_key)

        for c_idx, (fname_template, cond_label) in enumerate(conditions):
            fname = fname_template.format(key=model_key)
            fpath = results_dir / fname

            if not fpath.exists():
                continue

            with open(fpath) as f:
                data = json.load(f)
            report = data.get('classification_report', {})

            f1_scores = []
            for emotion in EMOTIONS:
                em_data = report.get(emotion, {})
                f1_scores.append(em_data.get('f1-score', 0))

            offset = (c_idx - 0.5) * width
            bars = ax.bar(x + offset, f1_scores, width,
                         label=cond_label, color=bar_colors[c_idx], alpha=0.85)

            # Add value labels
            for bar, val in zip(bars, f1_scores):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f'{val:.2f}', ha='center', va='bottom', fontsize=8)

        ax.set_title(model_name, fontsize=13, fontweight='bold')
        ax.set_xlabel('Emotion')
        ax.set_xticks(x)
        ax.set_xticklabels(emotion_labels, rotation=30, ha='right')
        ax.set_ylim(0, 1.15)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

    axes[0].set_ylabel('F1 Score')
    plt.suptitle('Per-Emotion F1: Clean vs. Extreme Noise (0 dB)',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_path = output_dir / "per_emotion_comparison.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[INFO] Per-emotion comparison saved to {save_path}")


# ============================================================
# 6. Mitigation Effectiveness Chart
# ============================================================
def plot_mitigation_effectiveness(
    results_dir: Path = RESULTS_DIR,
    output_dir: Path = FIGURES_DIR,
):
    """
    Grouped bar chart showing accuracy recovery after noise reduction.
    For each noise type and SNR: noisy accuracy vs. denoised accuracy.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    for ax_idx, model_key in enumerate(["A", "B"]):
        ax = axes[ax_idx]
        model_name = get_model_display_name(model_key)

        categories = []
        noisy_vals = []
        denoised_vals = []
        clean_val = None

        # Get clean baseline
        clean_path = results_dir / f"exp1_model_{model_key}_clean.json"
        if clean_path.exists():
            with open(clean_path) as f:
                clean_val = json.load(f)['wa']

        for noise_type in NOISE_TYPES:
            for snr in SNR_LEVELS:
                cat = f"{noise_type.capitalize()}\n{snr}dB"
                categories.append(cat)

                # Noisy
                noisy_path = results_dir / f"exp2_model_{model_key}_{noise_type}_snr{snr}.json"
                if noisy_path.exists():
                    with open(noisy_path) as f:
                        noisy_vals.append(json.load(f)['wa'])
                else:
                    noisy_vals.append(0)

                # Denoised
                dn_path = results_dir / f"exp3_model_{model_key}_{noise_type}_snr{snr}_denoised.json"
                if dn_path.exists():
                    with open(dn_path) as f:
                        denoised_vals.append(json.load(f)['wa'])
                else:
                    denoised_vals.append(0)

        x = np.arange(len(categories))
        width = 0.35

        ax.bar(x - width/2, noisy_vals, width, label='Noisy', color='#EF5350', alpha=0.85)
        ax.bar(x + width/2, denoised_vals, width, label='Denoised', color='#66BB6A', alpha=0.85)

        if clean_val is not None:
            ax.axhline(y=clean_val, color='#1976D2', linestyle='--',
                      linewidth=1.5, label=f'Clean Baseline ({clean_val:.2f})')

        ax.set_title(model_name, fontsize=13, fontweight='bold')
        ax.set_xlabel('Noise Condition')
        ax.set_xticks(x)
        ax.set_xticklabels(categories, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=9)
        ax.grid(axis='y', alpha=0.3)

    axes[0].set_ylabel('Weighted Accuracy')
    plt.suptitle('Noise Mitigation Effectiveness (Spectral Gating)',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_path = output_dir / "mitigation_effectiveness.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[INFO] Mitigation effectiveness chart saved to {save_path}")


# ============================================================
# Generate All Figures
# ============================================================
def generate_all_visualizations():
    """Run all visualization functions."""
    print("=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70)

    df = generate_performance_table()
    plot_degradation_curves()
    plot_degradation_curves(metric='f1_macro', metric_label='Macro F1 Score')
    plot_confusion_matrices()
    plot_training_curves()
    plot_per_emotion_comparison()
    plot_mitigation_effectiveness()

    print("\n✅ All visualizations generated successfully!")
    print(f"   Figures: {FIGURES_DIR}")
    print(f"   Results: {RESULTS_DIR}")

    return df


if __name__ == "__main__":
    generate_all_visualizations()
