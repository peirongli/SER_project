"""
Download CASIA Dataset from HuggingFace
=========================================
Downloads BillyLin/CASIA_speech_emotion_recognition via Parquet
and organizes into the project's expected directory structure.

Usage:
    python download_casia.py
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import os
import re
import numpy as np
import soundfile as sf
import pandas as pd
from pathlib import Path
from collections import defaultdict
from urllib.request import urlretrieve

from config import CASIA_DIR, SAMPLE_RATE

# ============================================================
# Constants
# ============================================================
PARQUET_URL = (
    "https://huggingface.co/datasets/BillyLin/CASIA_speech_emotion_recognition/"
    "resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)

EMOTIONS = ["angry", "fear", "happy", "neutral", "sad", "surprise"]

# Label int -> emotion (based on alphabetical order in HF dataset)
LABEL_TO_EMOTION = {i: e for i, e in enumerate(EMOTIONS)}

# Speaker name -> standardized Actor ID
SPEAKER_MAP = {
    "ZhaoZuoxiang": "Actor_01",
    "liuchanhg":    "Actor_02",
    "wangzhe":      "Actor_03",
    "zhaoquanyin":  "Actor_04",
}


def parse_filename(path: str) -> dict:
    """
    Parse CASIA filename like '201-angry-ZhaoZuoxiang.wav'
    Returns dict with utterance_id, emotion, speaker_name.
    """
    stem = Path(path).stem  # '201-angry-ZhaoZuoxiang'
    parts = stem.split('-')
    # Format: {number}-{emotion}-{speaker}
    if len(parts) >= 3:
        return {
            'utterance_id': parts[0],
            'emotion': parts[1].lower(),
            'speaker_name': parts[2],
        }
    return None


def download_and_organize():
    print("=" * 65)
    print("  DOWNLOADING CASIA DATASET FROM HUGGINGFACE")
    print("=" * 65)

    # --- Step 1: Download Parquet ---
    cache_dir = Path("data") / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = cache_dir / "casia_train.parquet"

    if parquet_path.exists():
        size_mb = parquet_path.stat().st_size / (1024 * 1024)
        print(f"\n[1/4] Using cached Parquet ({size_mb:.1f} MB): {parquet_path}")
    else:
        print(f"\n[1/4] Downloading Parquet from HuggingFace (~70 MB)...")
        def progress(blk, blk_sz, total):
            dl = blk * blk_sz
            if total > 0:
                print(f"\r  {dl/(1024*1024):.1f}/{total/(1024*1024):.1f} MB ({min(100,dl*100//total)}%)",
                      end="", flush=True)
        urlretrieve(PARQUET_URL, str(parquet_path), reporthook=progress)
        print("\n  Done.")

    # --- Step 2: Read Parquet ---
    print(f"\n[2/4] Reading Parquet...")
    df = pd.read_parquet(parquet_path)
    print(f"  Rows: {len(df)}")
    print(f"  Columns: {list(df.columns)}")

    # Verify label -> emotion mapping from filenames
    sample_checks = []
    for i in range(min(24, len(df))):
        row = df.iloc[i]
        info = parse_filename(row['audio']['path'])
        if info:
            sample_checks.append((row['label'], info['emotion']))

    print(f"\n  Label verification (label -> filename emotion):")
    seen = set()
    for label_int, emo in sample_checks:
        if label_int not in seen:
            seen.add(label_int)
            print(f"    {label_int} -> {emo}")

    # --- Step 3: Extract and save ---
    print(f"\n[3/4] Extracting audio files to {CASIA_DIR} ...")
    CASIA_DIR.mkdir(parents=True, exist_ok=True)
    for e in EMOTIONS:
        (CASIA_DIR / e).mkdir(parents=True, exist_ok=True)

    stats = defaultdict(lambda: defaultdict(int))
    saved = 0
    errors = 0

    for idx, row in df.iterrows():
        try:
            # Get emotion from label int
            label_int = int(row['label'])
            audio_data = row['audio']
            orig_path = audio_data.get('path', '')
            audio_bytes = audio_data['bytes']

            # Parse filename for emotion + speaker
            info = parse_filename(orig_path)
            if info:
                emotion = info['emotion']
                speaker_name = info['speaker_name']
                utterance_id = info['utterance_id']
                speaker_id = SPEAKER_MAP.get(speaker_name, f"Speaker_{speaker_name}")
            else:
                # Fallback to label int
                emotion = LABEL_TO_EMOTION.get(label_int, f"unknown_{label_int}")
                speaker_id = "Unknown"
                utterance_id = f"{idx:04d}"

            # Decode WAV bytes
            buf = io.BytesIO(audio_bytes)
            waveform, orig_sr = sf.read(buf, dtype='float32')
            if waveform.ndim > 1:
                waveform = waveform.mean(axis=1)

            # Resample to 16kHz if needed
            if orig_sr != SAMPLE_RATE:
                import librosa
                waveform = librosa.resample(waveform, orig_sr=orig_sr, target_sr=SAMPLE_RATE)

            # Save file
            filename = f"{speaker_id}_{emotion}_{utterance_id}.wav"
            filepath = CASIA_DIR / emotion / filename
            sf.write(str(filepath), waveform, SAMPLE_RATE)

            stats[emotion][speaker_id] += 1
            saved += 1

            if saved % 300 == 0:
                print(f"  Saved {saved}/{len(df)}...")

        except Exception as e:
            errors += 1
            if errors <= 3:
                print(f"  [ERROR] Row {idx}: {e}")

    # --- Step 4: Summary ---
    print(f"\n[4/4] Complete!")
    print(f"  Total saved: {saved} | Errors: {errors}")

    all_speakers = sorted(set(s for e in stats.values() for s in e.keys()))
    print(f"\n  Speakers found: {all_speakers}")
    print(f"\n  Distribution:")
    header = f"  {'Emotion':<12}" + "".join(f"{sp:>14}" for sp in all_speakers) + f"{'Total':>8}"
    print(header)
    print(f"  {'-' * (len(header) - 2)}")
    grand_total = 0
    for emotion in EMOTIONS:
        if emotion in stats:
            line = f"  {emotion:<12}"
            total = 0
            for sp in all_speakers:
                c = stats[emotion].get(sp, 0)
                line += f"{c:>14}"
                total += c
            line += f"{total:>8}"
            print(line)
            grand_total += total
    print(f"  {'':>12}" + "".join(f"{'':>14}" for _ in all_speakers) + f"{grand_total:>8}")

    print(f"\n  Directory listing:")
    for d in sorted(CASIA_DIR.iterdir()):
        if d.is_dir() and d.name in EMOTIONS:
            n = len(list(d.glob("*.wav")))
            print(f"    {d.name}/ -> {n} files")

    print(f"\n  Dataset ready! Run 'python run_all.py' to start experiments.")


if __name__ == "__main__":
    download_and_organize()
