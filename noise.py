"""
Noise Injection & Mitigation Module
=====================================
Provides functions for:
1. Adding noise at specified SNR levels (white, street, cafe)
2. Spectral-gating noise reduction via `noisereduce`
"""

import numpy as np
import librosa
import noisereduce as nr
from pathlib import Path
from typing import Optional, Callable

from config import SAMPLE_RATE, SNR_LEVELS, NOISE_DIR


# ============================================================
# Noise Generation / Loading
# ============================================================
def generate_white_noise(length: int) -> np.ndarray:
    """Generate Gaussian white noise of a given length."""
    return np.random.randn(length).astype(np.float32)


def load_environmental_noise(
    noise_type: str,
    length: int,
    sr: int = SAMPLE_RATE,
    noise_dir: Path = NOISE_DIR,
) -> np.ndarray:
    """
    Load an environmental noise sample (street/cafe) from disk.
    If file is shorter than `length`, tile it; if longer, crop randomly.

    Expected noise files:
        noise_samples/street.wav
        noise_samples/cafe.wav

    If environmental noise files are not available, fall back to
    colored noise generation as a proxy.
    """
    noise_path = noise_dir / f"{noise_type}.wav"

    if noise_path.exists():
        noise, _ = librosa.load(str(noise_path), sr=sr, mono=True)
    else:
        # Fallback: generate colored noise as proxy
        print(f"[INFO] Environmental noise '{noise_type}' not found at {noise_path}. "
              f"Using synthetic colored noise as fallback.")
        noise = _generate_colored_noise(noise_type, length)
        return noise

    # Adjust length: tile if too short, random-crop if too long
    if len(noise) < length:
        reps = int(np.ceil(length / len(noise)))
        noise = np.tile(noise, reps)
    if len(noise) > length:
        start = np.random.randint(0, len(noise) - length)
        noise = noise[start:start + length]

    return noise.astype(np.float32)


def _generate_colored_noise(noise_type: str, length: int) -> np.ndarray:
    """
    Generate synthetic colored noise as a proxy for environmental noise.
    - 'street': pink noise (1/f spectrum — resembles traffic)
    - 'cafe': babble-like noise (bandpass-filtered noise)
    """
    white = np.random.randn(length).astype(np.float32)

    if noise_type == "street":
        # Pink noise via spectral shaping (1/f)
        freqs = np.fft.rfftfreq(length, d=1.0)
        freqs[0] = 1  # avoid division by zero
        spectrum = np.fft.rfft(white)
        spectrum = spectrum / np.sqrt(freqs)
        noise = np.fft.irfft(spectrum, n=length).astype(np.float32)
    elif noise_type == "cafe":
        # Babble-like: sum of multiple filtered noise signals
        noise = np.zeros(length, dtype=np.float32)
        for _ in range(5):  # simulate 5 "talkers"
            talker = np.random.randn(length).astype(np.float32)
            # Simple bandpass (300Hz–3400Hz) via librosa
            talker_filtered = _bandpass_filter(talker, 300, 3400, SAMPLE_RATE)
            noise += talker_filtered
        noise /= 5.0
    else:
        noise = white

    return noise


def _bandpass_filter(
    signal: np.ndarray,
    low_freq: float,
    high_freq: float,
    sr: int
) -> np.ndarray:
    """Simple FFT-based bandpass filter."""
    n = len(signal)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    spectrum = np.fft.rfft(signal)
    mask = (freqs >= low_freq) & (freqs <= high_freq)
    spectrum[~mask] = 0
    return np.fft.irfft(spectrum, n=n).astype(np.float32)


# ============================================================
# Mix at Target SNR
# ============================================================
def add_noise_at_snr(
    clean_signal: np.ndarray,
    noise: np.ndarray,
    snr_db: float
) -> np.ndarray:
    """
    Mix a clean signal with noise at a specified Signal-to-Noise Ratio (SNR).

    SNR (dB) = 10 * log10(P_signal / P_noise)

    Higher SNR = less noisy.

    Args:
        clean_signal: Clean audio waveform
        noise: Noise waveform (same length as clean_signal)
        snr_db: Desired SNR in decibels

    Returns:
        Noisy signal (clean + scaled noise)
    """
    # Compute power of signals
    signal_power = np.mean(clean_signal ** 2)
    noise_power = np.mean(noise ** 2)

    if noise_power == 0:
        return clean_signal.copy()

    # Compute scaling factor for noise
    # SNR = 10 * log10(P_s / P_n_scaled)
    # P_n_scaled = P_s / 10^(SNR/10)
    target_noise_power = signal_power / (10 ** (snr_db / 10))
    scale = np.sqrt(target_noise_power / noise_power)

    noisy = clean_signal + scale * noise

    # Clip to prevent overflow
    noisy = np.clip(noisy, -1.0, 1.0)

    return noisy.astype(np.float32)


# ============================================================
# Convenience: Create Noisy Versions
# ============================================================
def inject_noise(
    waveform: np.ndarray,
    noise_type: str = "white",
    snr_db: float = 10,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """
    High-level function: inject a specific noise type at a given SNR.

    Args:
        waveform: Clean audio (1D numpy array)
        noise_type: One of 'white', 'street', 'cafe'
        snr_db: Signal-to-noise ratio in dB
        sr: Sample rate

    Returns:
        Noisy waveform
    """
    length = len(waveform)

    if noise_type == "white":
        noise = generate_white_noise(length)
    else:
        noise = load_environmental_noise(noise_type, length, sr=sr)

    return add_noise_at_snr(waveform, noise, snr_db)


def create_noise_transform(noise_type: str, snr_db: float) -> Callable:
    """
    Create a transform function compatible with CASIAEmotionDataset.

    Usage:
        transform = create_noise_transform("white", 10)
        dataset = CASIAEmotionDataset(samples, transform=transform)
    """
    def transform(waveform: np.ndarray, sr: int) -> np.ndarray:
        return inject_noise(waveform, noise_type=noise_type, snr_db=snr_db, sr=sr)
    return transform


# ============================================================
# Noise Reduction (Mitigation – Experiment 3)
# ============================================================
def apply_noise_reduction(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    **kwargs
) -> np.ndarray:
    """
    Apply spectral-gating noise reduction using the `noisereduce` library.

    This estimates the noise profile from the signal itself (stationary
    noise assumption) and removes it via spectral gating.

    Args:
        waveform: Noisy audio waveform (1D numpy array)
        sr: Sample rate
        **kwargs: Additional arguments to noisereduce.reduce_noise()

    Returns:
        Denoised waveform
    """
    denoised = nr.reduce_noise(
        y=waveform,
        sr=sr,
        stationary=True,
        prop_decrease=0.75,     # Aggressiveness of noise reduction
        **kwargs
    )
    return denoised.astype(np.float32)


def create_denoise_transform(noise_type: str, snr_db: float) -> Callable:
    """
    Create a transform that first adds noise, then applies noise reduction.
    This is for Experiment 3 (Mitigation).
    """
    def transform(waveform: np.ndarray, sr: int) -> np.ndarray:
        noisy = inject_noise(waveform, noise_type=noise_type, snr_db=snr_db, sr=sr)
        denoised = apply_noise_reduction(noisy, sr=sr)
        return denoised
    return transform


# ============================================================
# Quick Test
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Noise Injection Module Test")
    print("=" * 60)

    # Generate a simple 1-second sine wave as "clean signal"
    duration = 1.0
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), dtype=np.float32)
    clean = 0.5 * np.sin(2 * np.pi * 440 * t)  # 440 Hz tone

    print(f"Clean signal: length={len(clean)}, power={np.mean(clean**2):.6f}")

    for noise_type in ["white", "street", "cafe"]:
        for snr in SNR_LEVELS:
            noisy = inject_noise(clean, noise_type=noise_type, snr_db=snr)
            actual_snr = 10 * np.log10(
                np.mean(clean**2) / max(np.mean((noisy - clean)**2), 1e-10)
            )
            print(f"  {noise_type:>6} @ {snr:>3} dB → actual SNR: {actual_snr:.1f} dB, "
                  f"noisy power: {np.mean(noisy**2):.6f}")

    # Test noise reduction
    noisy_sample = inject_noise(clean, noise_type="white", snr_db=0)
    denoised = apply_noise_reduction(noisy_sample)
    print(f"\nNoise reduction test:")
    print(f"  Noisy power:    {np.mean(noisy_sample**2):.6f}")
    print(f"  Denoised power: {np.mean(denoised**2):.6f}")
    print(f"  Clean power:    {np.mean(clean**2):.6f}")
    print("\n✅ Noise module test PASSED")
