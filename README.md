# Robustness Analysis of Mandarin Speech Emotion Recognition under Real-World Acoustic Interference

## Project Overview

This project benchmarks the robustness of Chinese-specific vs. general SSL (Self-Supervised Learning) models for Speech Emotion Recognition (SER) under varying noise conditions, using the CASIA Chinese Emotion Corpus.

### Key Research Questions
1. How do pre-trained wav2vec2 models perform on clean Mandarin emotional speech?
2. How does performance degrade under different types and levels of acoustic noise?
3. Can spectral-gating noise reduction recover lost accuracy?
4. Does a Chinese-pre-trained model offer better noise robustness than an English-pre-trained one?

---

## Quick Start (Step-by-Step)

### Step 1: Install Python Dependencies

> **Important**: Install the CUDA version of PyTorch for GPU acceleration.
> The plain `pip install torch` installs CPU-only on some systems.

```bash
# Option A: Install everything in one go (RECOMMENDED for NVIDIA GPU)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# Option B: If you DON'T have an NVIDIA GPU (CPU-only, will be slow)
pip install -r requirements.txt
```

Verify GPU is detected:
```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```
Expected output: `CUDA: True` and your GPU name.

### Step 2: Download the CASIA Dataset

The dataset is automatically downloaded from HuggingFace (~70 MB):

```bash
python download_casia.py
```

This will:
- Download the CASIA dataset (1200 samples, 6 emotions, 4 speakers)
- Organize files into `data/CASIA/{emotion}/` as 16kHz mono WAV
- Print a distribution summary when complete

Expected output:
```
Total saved: 1200 | Errors: 0
  angry/    -> 200 files
  fear/     -> 200 files
  happy/    -> 200 files
  neutral/  -> 200 files
  sad/      -> 200 files
  surprise/ -> 200 files
```

### Step 3: Prepare Noise Files

Environmental noise files (`street.wav`, `cafe.wav`) should already be in `data/noise_samples/`. If not, you have two options:

**Option A**: Download real environmental noise from [freesound.org](https://freesound.org) (search for "street ambiance", "cafe noise") and place them as:
```
data/noise_samples/street.wav
data/noise_samples/cafe.wav
```

**Option B**: The code will automatically generate synthetic colored noise as a fallback if these files are missing. This works fine for the experiments.

### Step 4: Run All Experiments

```bash
python run_all.py
```

This runs sequentially:
1. **Experiment 1**: Train both models on clean audio, evaluate baseline
2. **Experiment 2**: Test trained models under 9 noise conditions (3 types × 3 SNR levels)
3. **Experiment 3**: Apply spectral-gating denoising and re-evaluate
4. **Visualizations**: Generate all figures and summary tables

**Estimated runtime**:
| GPU | Total Time |
|-----|-----------|
| RTX 4090 (24GB) | ~10-15 min |
| RTX 3080 (10GB) | ~20-30 min |
| RTX 2060 (6GB)  | ~30-40 min |
| CPU only | ~4-6 hours |

### Step 5: Check Results

After completion, find results in:
```
outputs/
├── results/
│   ├── performance_summary.csv          # Full results table (main reference)
│   ├── exp1_model_A_clean.json          # Experiment 1 details
│   ├── exp1_model_B_clean.json
│   ├── exp2_model_*_*.json              # Experiment 2 details (18 files)
│   ├── exp3_model_*_*_denoised.json     # Experiment 3 details (18 files)
│   └── ...
├── figures/
│   ├── degradation_curve_wa.png         # Accuracy vs. SNR curves
│   ├── degradation_curve_f1_macro.png   # F1 vs. SNR curves
│   ├── confusion_matrix_model_A.png     # Clean vs. 0dB confusion matrices
│   ├── confusion_matrix_model_B.png
│   ├── training_curves.png              # Loss/Accuracy/F1 over epochs
│   ├── per_emotion_comparison.png       # Per-emotion F1 bar chart
│   └── mitigation_effectiveness.png     # Noisy vs. Denoised comparison
└── checkpoints/
    ├── exp1_model_A_clean_best.pt       # Best Model A weights
    └── exp1_model_B_clean_best.pt       # Best Model B weights
```

---

## Alternative: Run Experiments Individually

```bash
# Only Experiment 1 (must run first — trains the models)
python run_all.py --exp 1

# Only Experiment 2 (requires Exp1 checkpoints)
python run_all.py --exp 2

# Only Experiment 3 (requires Exp1 checkpoints)
python run_all.py --exp 3

# Only regenerate visualizations (after all experiments)
python run_all.py --viz

# Run a quick 3-minute pipeline sanity check (tiny data, 2 epochs)
python run_quick_test.py
```

---

## Project Structure

```
5052 project/
├── config.py                # Global configuration (paths, hyperparams, models)
├── dataset.py               # CASIA loading, preprocessing, speaker-independent split
├── noise.py                 # Noise injection (white/street/cafe) & spectral-gating denoising
├── models.py                # Wav2Vec2 backbone + MLP classification head
├── trainer.py               # Training loop, evaluation, early stopping, metrics
├── visualize.py             # Publication-quality figures & tables
│
├── download_casia.py        # Download CASIA from HuggingFace
├── run_experiment1.py       # Experiment 1: Clean baseline
├── run_experiment2.py       # Experiment 2: Noise stress test
├── run_experiment3.py       # Experiment 3: Noise mitigation
├── run_all.py               # Master script: all experiments + visualizations
├── run_quick_test.py        # Quick 3-min pipeline verification
├── prepare_data.py          # Data preparation checker
├── test_verify.py           # Unit tests for all modules
│
├── requirements.txt
├── README.md
│
├── data/
│   ├── CASIA/               # 1200 WAV files (auto-downloaded)
│   │   ├── angry/  (200)
│   │   ├── fear/   (200)
│   │   ├── happy/  (200)
│   │   ├── neutral/(200)
│   │   ├── sad/    (200)
│   │   └── surprise/(200)
│   └── noise_samples/       # Environmental noise (optional)
│       ├── street.wav
│       └── cafe.wav
│
└── outputs/
    ├── checkpoints/          # Best model weights (.pt)
    ├── results/              # JSON results & CSV summary
    └── figures/              # Generated plots (.png)
```

---

## Models

| Model | Pre-training Language | Pre-training Data | HuggingFace ID |
|-------|----------------------|-------------------|----------------|
| **Model A** (Baseline) | English | LibriSpeech 960h | `facebook/wav2vec2-base-960h` |
| **Model B** (Challenger) | Chinese | Chinese speech data | `TencentGameMate/chinese-wav2vec2-base` |

Both use the same architecture:
```
Wav2Vec2-base (95M params, partially frozen)
    → Mean Pooling over time
    → Linear(768, 256) → ReLU → Dropout(0.3)
    → Linear(256, 6)  → 6-class emotion output
```

Fine-tuning strategy:
- CNN feature extractor: **frozen** (always)
- First 8 of 12 transformer layers: **frozen**
- Last 4 transformer layers + MLP head: **trainable** (~25M params)

---

## Experiments

### Experiment 1: Clean Baseline
Train and evaluate both models on clean CASIA audio.
- **Split**: Speaker-independent (train: Actors 1-3 = 900 samples, test: Actor 4 = 300 samples)
- **Metrics**: Weighted Accuracy (WA), Unweighted Accuracy (UA), F1-score (weighted & macro)

### Experiment 2: Noise Stress Test
Test the clean-trained models on progressively noisier audio (test set only):

| Noise Type | Description |
|-----------|-------------|
| White | Gaussian white noise (static) |
| Street | Traffic/road ambiance (pink noise spectrum) |
| Cafe | Restaurant babble (multiple overlapping voices) |

| SNR Level | Severity |
|-----------|----------|
| +20 dB | Light — barely noticeable |
| +10 dB | Moderate — clearly audible |
| 0 dB | Extreme — signal and noise at equal power |

→ 3 noise types × 3 SNR levels = **9 conditions per model = 18 total evaluations**

### Experiment 3: Noise Mitigation
Apply `noisereduce` spectral gating to each noisy condition, then re-evaluate.
Tests whether a simple, off-the-shelf denoising algorithm can recover accuracy.

→ Same 18 evaluations, but with denoising applied first.

---

## Key Configuration (config.py)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `SAMPLE_RATE` | 16000 | Standardized audio sample rate |
| `MAX_DURATION_SEC` | 6.0 | Audio truncated/padded to this length |
| `BATCH_SIZE` | 8 | Training batch size |
| `NUM_EPOCHS` | 20 | Maximum training epochs |
| `PATIENCE` | 5 | Early stopping patience |
| `LEARNING_RATE` | 1e-4 | AdamW optimizer learning rate |
| `WEIGHT_DECAY` | 1e-2 | AdamW weight decay |
| `FREEZE_ENCODER_LAYERS` | 8 | Freeze first N of 12 transformer layers |
| `SNR_LEVELS` | [20, 10, 0] | Signal-to-noise ratios for testing (dB) |
| `SEED` | 42 | Random seed for reproducibility |

---

## Troubleshooting

### "CUDA not available" but I have an NVIDIA GPU
You installed the CPU-only PyTorch. Reinstall with CUDA:
```bash
pip uninstall torch torchaudio -y
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### Model download fails / times out
The wav2vec2 models (~360MB each) are downloaded from HuggingFace on first run. If you have network issues:
```bash
# Set HuggingFace mirror
export HF_ENDPOINT=https://hf-mirror.com

# Or pre-download models
python -c "from transformers import Wav2Vec2Model; Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base-960h')"
python -c "from transformers import Wav2Vec2Model; Wav2Vec2Model.from_pretrained('TencentGameMate/chinese-wav2vec2-base')"
```

### Out of GPU memory
Reduce batch size in `config.py`:
```python
BATCH_SIZE = 4  # default is 8
```
Or freeze more layers:
```python
FREEZE_ENCODER_LAYERS = 10  # default is 8, max is 12
```

### Environmental noise files missing
Not a problem — the code generates synthetic colored noise automatically as a fallback. Real noise files just give more realistic results.

---

## Reproducibility

- All random seeds fixed via `SEED = 42`
- Speaker-independent split ensures no voice leakage between train/test
- Results are deterministic when run on the same hardware with the same seed
