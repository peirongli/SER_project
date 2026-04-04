"""
Global Configuration for Mandarin SER Robustness Analysis
==========================================================
All hyperparameters, paths, and experiment settings in one place.
"""

# ============================================================
# Hugging Face Mirror Configuration
# ============================================================
# CRITICAL: Set this BEFORE any imports to ensure all HF downloads use the mirror
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from pathlib import Path

# ============================================================
# Paths
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
CASIA_DIR = DATA_DIR / "CASIA"           # Raw CASIA dataset root
NOISE_DIR = DATA_DIR / "noise_samples"   # Environmental noise files
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
RESULTS_DIR = OUTPUT_DIR / "results"
FIGURES_DIR = OUTPUT_DIR / "figures"

# Create directories
for d in [DATA_DIR, NOISE_DIR, OUTPUT_DIR, CHECKPOINT_DIR, RESULTS_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================================
# Dataset - CASIA
# ============================================================
EMOTIONS = ["angry", "fear", "happy", "neutral", "sad", "surprise"]
EMOTION_TO_IDX = {e: i for i, e in enumerate(EMOTIONS)}
IDX_TO_EMOTION = {i: e for i, e in enumerate(EMOTIONS)}
NUM_CLASSES = len(EMOTIONS)

# CASIA has 4 actors (speakers)
# Speaker-independent split: train on 3, test on 1
# We rotate the test speaker for cross-validation
SPEAKERS = ["Actor_01", "Actor_02", "Actor_03", "Actor_04"]
TEST_SPEAKER_ID = 3  # Index into SPEAKERS list (0-based); Actor_04 as default test

# ============================================================
# Audio Preprocessing
# ============================================================
SAMPLE_RATE = 16000        # Standardize to 16 kHz
MAX_DURATION_SEC = 6.0     # Truncate/pad to 6 seconds
MAX_LENGTH_SAMPLES = int(SAMPLE_RATE * MAX_DURATION_SEC)  # 96000

# ============================================================
# Models
# ============================================================
# Model A – English-pre-trained baseline
MODEL_A_NAME = "facebook/wav2vec2-base-960h"
# Model B – Chinese-pre-trained challenger
MODEL_B_NAME = "TencentGameMate/chinese-wav2vec2-base"

# Wav2Vec2-base hidden size
HIDDEN_SIZE = 768

# MLP Classification Head
MLP_HIDDEN = 256
MLP_DROPOUT = 0.3

# ============================================================
# Training Hyperparameters
# ============================================================
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-2
BATCH_SIZE = 8
NUM_EPOCHS = 20
PATIENCE = 5              # Early stopping patience
WARMUP_RATIO = 0.1
FREEZE_FEATURE_EXTRACTOR = True   # Freeze CNN feature extractor of wav2vec2
FREEZE_ENCODER_LAYERS = 8         # Freeze first N transformer layers (out of 12)

# ============================================================
# Noise / Experiment Settings
# ============================================================
# Signal-to-Noise Ratios (in dB) for stress test
SNR_LEVELS = [20, 10, 0]   # +20 dB (light), +10 dB (moderate), 0 dB (extreme)

NOISE_TYPES = ["white", "street", "cafe"]

# ============================================================
# Evaluation
# ============================================================
SEED = 42

# ============================================================
# Device
# ============================================================
import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
