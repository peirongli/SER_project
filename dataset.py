"""
Dataset & Preprocessing Module
===============================
Handles loading the CASIA dataset, audio preprocessing,
and speaker-independent train/test splitting.
"""

import os
import random
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import torch
import torchaudio
import librosa
from torch.utils.data import Dataset, DataLoader

from config import (
    CASIA_DIR, SAMPLE_RATE, MAX_LENGTH_SAMPLES,
    EMOTIONS, EMOTION_TO_IDX, SPEAKERS, TEST_SPEAKER_ID,
    BATCH_SIZE, SEED, NUM_CLASSES
)


# ============================================================
# CASIA Dataset Discovery
# ============================================================
def discover_casia_files(casia_root: Path = CASIA_DIR) -> List[Dict]:
    """
    Walk the CASIA dataset directory and collect audio file metadata.

    Expected CASIA structure (common layout):
        CASIA/
        ├── angry/
        │   ├── Actor_01_angry_001.wav
        │   ├── Actor_02_angry_001.wav
        │   └── ...
        ├── fear/
        ├── happy/
        ├── neutral/
        ├── sad/
        └── surprise/

    Alternatively, it may be organized by speaker:
        CASIA/
        ├── Actor_01/
        │   ├── angry/
        │   │   ├── 001.wav
        │   │   └── ...

    This function handles BOTH layouts by inferring emotion & speaker from
    the directory structure or filename.

    Returns:
        List of dicts with keys: 'path', 'emotion', 'speaker', 'label'
    """
    samples = []

    if not casia_root.exists():
        raise FileNotFoundError(
            f"CASIA directory not found at {casia_root}.\n"
            f"Please download the CASIA Emotion Corpus and place it under {casia_root}"
        )

    for wav_path in sorted(casia_root.rglob("*.wav")):
        parts = wav_path.relative_to(casia_root).parts
        fname = wav_path.stem.lower()

        emotion = None
        speaker = None

        # Strategy 1: emotion is a parent folder name
        for part in parts[:-1]:  # exclude filename
            part_lower = part.lower()
            if part_lower in EMOTIONS:
                emotion = part_lower
            # Detect speaker from folder like "Actor_01" or "speaker1"
            for sp in SPEAKERS:
                if sp.lower() in part_lower:
                    speaker = sp

        # Strategy 2: emotion/speaker encoded in filename
        if emotion is None:
            for e in EMOTIONS:
                if e in fname:
                    emotion = e
                    break
        if speaker is None:
            for sp in SPEAKERS:
                if sp.lower() in fname:
                    speaker = sp
                    break

        # Fallback: try numeric speaker IDs in filename
        if speaker is None:
            import re
            match = re.search(r'(\d{1,2})', fname)
            if match:
                idx = int(match.group(1))
                if 1 <= idx <= len(SPEAKERS):
                    speaker = SPEAKERS[idx - 1]

        if emotion is None or speaker is None:
            print(f"[WARNING] Could not parse emotion/speaker for {wav_path}, skipping.")
            continue

        samples.append({
            'path': str(wav_path),
            'emotion': emotion,
            'speaker': speaker,
            'label': EMOTION_TO_IDX[emotion],
        })

    print(f"[INFO] Discovered {len(samples)} samples from CASIA dataset")
    return samples


# ============================================================
# Speaker-Independent Split
# ============================================================
def speaker_independent_split(
    samples: List[Dict],
    test_speaker_idx: int = TEST_SPEAKER_ID
) -> Tuple[List[Dict], List[Dict]]:
    """
    Split samples into train/test based on speaker identity.

    Args:
        samples: List of sample dicts from discover_casia_files()
        test_speaker_idx: Index of the speaker to hold out for testing

    Returns:
        (train_samples, test_samples)
    """
    test_speaker = SPEAKERS[test_speaker_idx]
    train = [s for s in samples if s['speaker'] != test_speaker]
    test = [s for s in samples if s['speaker'] == test_speaker]

    print(f"[INFO] Speaker-Independent Split:")
    print(f"  Test speaker: {test_speaker}")
    print(f"  Train: {len(train)} samples | Test: {len(test)} samples")

    # Print class distribution
    for split_name, split_data in [("Train", train), ("Test", test)]:
        counts = {}
        for s in split_data:
            counts[s['emotion']] = counts.get(s['emotion'], 0) + 1
        print(f"  {split_name} distribution: {counts}")

    return train, test


# ============================================================
# Audio Loading & Preprocessing
# ============================================================
def load_and_preprocess_audio(
    file_path: str,
    target_sr: int = SAMPLE_RATE,
    max_length: int = MAX_LENGTH_SAMPLES
) -> np.ndarray:
    """
    Load an audio file and preprocess it:
    1. Resample to target sample rate (16kHz)
    2. Convert to mono
    3. Normalize amplitude to [-1, 1]
    4. Pad or truncate to fixed length

    Args:
        file_path: Path to .wav file
        target_sr: Target sample rate
        max_length: Maximum number of samples

    Returns:
        Preprocessed audio as numpy array of shape (max_length,)
    """
    # Load with librosa (auto-resamples & converts to mono)
    waveform, sr = librosa.load(file_path, sr=target_sr, mono=True)

    # Normalize to [-1, 1]
    max_val = np.max(np.abs(waveform))
    if max_val > 0:
        waveform = waveform / max_val

    # Pad or truncate
    if len(waveform) < max_length:
        waveform = np.pad(waveform, (0, max_length - len(waveform)), mode='constant')
    else:
        waveform = waveform[:max_length]

    return waveform


# ============================================================
# PyTorch Dataset
# ============================================================
class CASIAEmotionDataset(Dataset):
    """
    PyTorch Dataset for CASIA emotion recognition.
    Handles audio loading, preprocessing, and optional noise injection.
    """

    def __init__(
        self,
        samples: List[Dict],
        target_sr: int = SAMPLE_RATE,
        max_length: int = MAX_LENGTH_SAMPLES,
        transform=None,    # Optional audio transform (e.g., noise injection)
    ):
        self.samples = samples
        self.target_sr = target_sr
        self.max_length = max_length
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        waveform = load_and_preprocess_audio(
            sample['path'],
            target_sr=self.target_sr,
            max_length=self.max_length
        )

        # Apply optional transform (noise injection, etc.)
        if self.transform is not None:
            waveform = self.transform(waveform, self.target_sr)

        return {
            'waveform': torch.tensor(waveform, dtype=torch.float32),
            'label': torch.tensor(sample['label'], dtype=torch.long),
            'emotion': sample['emotion'],
            'speaker': sample['speaker'],
            'path': sample['path'],
        }


def collate_fn(batch):
    """Custom collate to stack waveforms and labels."""
    waveforms = torch.stack([item['waveform'] for item in batch])
    labels = torch.stack([item['label'] for item in batch])
    return {
        'waveform': waveforms,
        'label': labels,
        'emotion': [item['emotion'] for item in batch],
        'speaker': [item['speaker'] for item in batch],
        'path': [item['path'] for item in batch],
    }


def get_dataloaders(
    train_samples: List[Dict],
    test_samples: List[Dict],
    batch_size: int = BATCH_SIZE,
    transform=None,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and test DataLoaders.
    """
    train_dataset = CASIAEmotionDataset(train_samples, transform=transform)
    test_dataset = CASIAEmotionDataset(test_samples)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,     # Set > 0 if on Linux
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    return train_loader, test_loader


# ============================================================
# Quick Sanity Check
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("CASIA Dataset Sanity Check")
    print("=" * 60)

    try:
        samples = discover_casia_files()
        train, test = speaker_independent_split(samples)

        # Test loading a sample
        if train:
            sample = train[0]
            waveform = load_and_preprocess_audio(sample['path'])
            print(f"\nSample audio shape: {waveform.shape}")
            print(f"  Emotion: {sample['emotion']}, Speaker: {sample['speaker']}")
            print(f"  Min: {waveform.min():.4f}, Max: {waveform.max():.4f}")

        # Test dataset & dataloader
        train_loader, test_loader = get_dataloaders(train, test)
        batch = next(iter(train_loader))
        print(f"\nBatch waveform shape: {batch['waveform'].shape}")
        print(f"Batch labels: {batch['label']}")
        print("\n✅ Dataset sanity check PASSED")
    except FileNotFoundError as e:
        print(f"\n⚠️ {e}")
        print("Please place the CASIA dataset in the expected directory.")
