"""
Master Experiment Runner
=========================
Runs all three experiments sequentially and generates
final visualizations and summary report.

Usage:
    python run_all.py [--exp 1] [--exp 2] [--exp 3] [--viz]

If no arguments provided, runs everything in order.
"""

# CRITICAL: Set HF mirror before any other imports
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import argparse
import sys
import time
from datetime import datetime

from config import RESULTS_DIR, FIGURES_DIR


def main():
    parser = argparse.ArgumentParser(
        description="Mandarin SER Robustness Analysis - Master Runner"
    )
    parser.add_argument(
        '--exp', type=int, nargs='+', default=None,
        help='Which experiments to run (1, 2, 3). Default: all.'
    )
    parser.add_argument(
        '--viz', action='store_true', default=False,
        help='Only generate visualizations (skip training).'
    )
    args = parser.parse_args()

    experiments = args.exp if args.exp else [1, 2, 3]
    start_time = time.time()

    print("╔" + "═" * 68 + "╗")
    print("║  Mandarin SER Robustness Analysis — Master Runner" + " " * 17 + "║")
    print("║  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + " " * 43 + "║")
    print("╚" + "═" * 68 + "╝")

    if not args.viz:
        # ---- Experiment 1 ----
        if 1 in experiments:
            print("\n" + "▶" * 35)
            print("▶ RUNNING EXPERIMENT 1: Clean Baseline")
            print("▶" * 35 + "\n")
            from run_experiment1 import run_experiment1
            run_experiment1()

        # ---- Experiment 2 ----
        if 2 in experiments:
            print("\n" + "▶" * 35)
            print("▶ RUNNING EXPERIMENT 2: Noise Stress Test")
            print("▶" * 35 + "\n")
            from run_experiment2 import run_experiment2
            run_experiment2()

        # ---- Experiment 3 ----
        if 3 in experiments:
            print("\n" + "▶" * 35)
            print("▶ RUNNING EXPERIMENT 3: Noise Mitigation")
            print("▶" * 35 + "\n")
            from run_experiment3 import run_experiment3
            run_experiment3()

    # ---- Visualizations ----
    print("\n" + "▶" * 35)
    print("▶ GENERATING VISUALIZATIONS")
    print("▶" * 35 + "\n")
    from visualize import generate_all_visualizations
    df = generate_all_visualizations()

    # ---- Summary ----
    elapsed = time.time() - start_time
    print("\n╔" + "═" * 68 + "╗")
    print("║  ALL EXPERIMENTS COMPLETE" + " " * 43 + "║")
    print(f"║  Total time: {elapsed/60:.1f} minutes" + " " * (51 - len(f"{elapsed/60:.1f}")) + "║")
    print(f"║  Results: {RESULTS_DIR}" + " " * max(0, 57 - len(str(RESULTS_DIR))) + "║")
    print(f"║  Figures: {FIGURES_DIR}" + " " * max(0, 57 - len(str(FIGURES_DIR))) + "║")
    print("╚" + "═" * 68 + "╝")


if __name__ == "__main__":
    main()
