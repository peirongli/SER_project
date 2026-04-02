"""
Utility: Data Preparation & Download Helper
=============================================
Helps set up the CASIA dataset and environmental noise files.
"""

import os
import sys
from pathlib import Path

from config import CASIA_DIR, NOISE_DIR, SAMPLE_RATE


def check_dataset():
    """Check if the CASIA dataset is properly set up."""
    print("=" * 60)
    print("DATA PREPARATION CHECK")
    print("=" * 60)

    # Check CASIA
    print(f"\n📁 Checking CASIA dataset at: {CASIA_DIR}")
    if CASIA_DIR.exists():
        wav_files = list(CASIA_DIR.rglob("*.wav"))
        print(f"  ✅ Directory exists")
        print(f"  📊 Found {len(wav_files)} .wav files")

        if len(wav_files) > 0:
            # Preview structure
            print(f"\n  Sample files:")
            for f in wav_files[:5]:
                print(f"    {f.relative_to(CASIA_DIR)}")
            if len(wav_files) > 5:
                print(f"    ... and {len(wav_files) - 5} more")
        else:
            print("  ⚠️ No .wav files found! Please check the directory structure.")
    else:
        print(f"  ❌ Directory not found!")
        print(f"\n  Please download the CASIA Emotion Corpus and place it at:")
        print(f"  {CASIA_DIR}")
        print(f"\n  Expected structure:")
        print(f"  {CASIA_DIR}/")
        print(f"  ├── angry/")
        print(f"  │   ├── Actor_01_angry_001.wav")
        print(f"  │   └── ...")
        print(f"  ├── fear/")
        print(f"  ├── happy/")
        print(f"  ├── neutral/")
        print(f"  ├── sad/")
        print(f"  └── surprise/")

    # Check noise files
    print(f"\n📁 Checking noise samples at: {NOISE_DIR}")
    if NOISE_DIR.exists():
        noise_files = list(NOISE_DIR.rglob("*.wav"))
        print(f"  ✅ Directory exists")
        print(f"  📊 Found {len(noise_files)} noise files")
        for f in noise_files:
            print(f"    {f.name}")
    else:
        print(f"  ℹ️ Directory not found (will be created automatically)")

    print(f"\n  Environmental noise files are OPTIONAL.")
    print(f"  If not provided, synthetic colored noise will be used as a proxy.")
    print(f"  To use real noise, place these files in {NOISE_DIR}:")
    print(f"    street.wav  — street/traffic ambiance")
    print(f"    cafe.wav    — cafe/restaurant ambiance")
    print(f"\n  Recommended source: freesound.org (search for 'street ambiance', 'cafe noise')")
    print(f"  Make sure files are at least 10 seconds long.")


def generate_sample_noise():
    """Generate synthetic noise files for testing (if no real ones are available)."""
    import numpy as np
    import soundfile as sf

    NOISE_DIR.mkdir(parents=True, exist_ok=True)
    duration_sec = 30  # 30 seconds of noise

    for noise_type in ["street", "cafe"]:
        fpath = NOISE_DIR / f"{noise_type}.wav"
        if fpath.exists():
            print(f"  Noise file already exists: {fpath}")
            continue

        print(f"  Generating synthetic {noise_type} noise ({duration_sec}s) ...")
        length = int(SAMPLE_RATE * duration_sec)
        white = np.random.randn(length).astype(np.float32)

        if noise_type == "street":
            # Pink noise
            freqs = np.fft.rfftfreq(length, d=1.0)
            freqs[0] = 1
            spectrum = np.fft.rfft(white)
            spectrum = spectrum / np.sqrt(freqs)
            noise = np.fft.irfft(spectrum, n=length).astype(np.float32)
        else:
            # Babble noise
            noise = np.zeros(length, dtype=np.float32)
            for _ in range(8):
                talker = np.random.randn(length).astype(np.float32)
                # Simple bandpass
                n = len(talker)
                ffreqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
                spec = np.fft.rfft(talker)
                mask = (ffreqs >= 200) & (ffreqs <= 4000)
                spec[~mask] = 0
                talker = np.fft.irfft(spec, n=n).astype(np.float32)
                noise += talker
            noise /= 8.0

        # Normalize
        noise = noise / np.max(np.abs(noise)) * 0.8
        sf.write(str(fpath), noise, SAMPLE_RATE)
        print(f"  ✅ Saved: {fpath}")

    print("\n✅ Noise files ready!")


if __name__ == "__main__":
    check_dataset()

    # Ask if user wants to generate synthetic noise
    print("\n" + "-" * 60)
    resp = input("\nGenerate synthetic noise files for testing? (y/n): ").strip().lower()
    if resp == 'y':
        generate_sample_noise()
    else:
        print("Skipped noise generation.")
