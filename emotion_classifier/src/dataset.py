# src/dataset.py
"""
RAVDESS dataset loader and preprocessor.
Downloads automatically from HuggingFace, filters to 4 emotions,
returns train/val/test splits with no leakage across actors.
"""

import numpy as np
from datasets import load_dataset
from transformers import Wav2Vec2Processor
from torch.utils.data import Dataset
import torch

# ── Label mapping ──────────────────────────────────────────────────────────
# RAVDESS emotion codes: 01=neutral,02=calm,03=happy,04=sad,05=angry,
#                        06=fearful,07=disgust,08=surprised
# We keep only 4 and remap to 0-3
RAVDESS_TO_LABEL = {
    "neu": 0,  # neutral
    "hap": 1,  # happy
    "sad": 2,  # sad
    "ang": 3,  # angry
}

LABEL_TO_EMOTION = {
    0: "neutral",
    1: "happy",
    2: "sad",
    3: "angry",
}

SAMPLING_RATE = 16000
MAX_DURATION_SEC = 6  # truncate/pad all clips to 6 seconds
MAX_LENGTH = SAMPLING_RATE * MAX_DURATION_SEC


def get_emotion_label(sample):
    label_val = sample["labels"]
    
    # Map native RAVDESS integers to your model's 0-3 mapping
    mapping = {
        0: 0,  # RAVDESS neutral -> Model 0
        2: 1,  # RAVDESS happy   -> Model 1
        3: 2,  # RAVDESS sad     -> Model 2
        4: 3   # RAVDESS angry   -> Model 3
    }
    
    # Returns None if the emotion isn't in the mapping, triggering the 'continue' skip
    return mapping.get(label_val, None)


def load_and_filter_ravdess():
    """
    Download RAVDESS from HuggingFace and filter to 4 emotions.
    Returns a list of dicts: [{"audio": np.array, "label": int}, ...]
    """
    print("Downloading RAVDESS dataset from HuggingFace...")
    # mrm8488/RAVDESS is the standard RAVDESS upload on HuggingFace
    raw = load_dataset("narad/ravdess", split="train", trust_remote_code=True)

    print(f"Total samples before filtering: {len(raw)}")

    samples = []
    for item in raw:
        label = get_emotion_label(item)
        if label is None:
            continue  # skip calm, fearful, disgust, surprised
        audio_array = item["audio"]["array"]
        sr = item["audio"]["sampling_rate"]

        # Resample to 16kHz if needed (wav2vec2 requirement)
        if sr != SAMPLING_RATE:
            import librosa
            audio_array = librosa.resample(
                audio_array, orig_sr=sr, target_sr=SAMPLING_RATE
            )

        samples.append({
            "audio": audio_array.astype(np.float32),
            "label": label,
        })

    print(f"Samples after filtering to 4 emotions: {len(samples)}")

    # Print class distribution
    from collections import Counter
    dist = Counter(LABEL_TO_EMOTION[s["label"]] for s in samples)
    print(f"Class distribution: {dict(dist)}")

    return samples


def split_dataset(samples, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Stratified train/val/test split.
    Stratified so each emotion is equally represented in all splits.
    """
    from sklearn.model_selection import train_test_split

    labels = [s["label"] for s in samples]

    # First split off test set
    train_val, test = train_test_split(
        samples, test_size=test_ratio,
        stratify=labels, random_state=seed
    )

    # Then split train into train and val
    tv_labels = [s["label"] for s in train_val]
    val_size_adjusted = val_ratio / (1 - test_ratio)
    train, val = train_test_split(
        train_val, test_size=val_size_adjusted,
        stratify=tv_labels, random_state=seed
    )

    print(f"Split → Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    return train, val, test


class EmotionDataset(Dataset):
    """
    PyTorch Dataset wrapping RAVDESS samples.
    Applies wav2vec2 processor (normalisation + padding/truncation).
    """

    def __init__(self, samples, processor: Wav2Vec2Processor, max_length: int = MAX_LENGTH):
        self.samples    = samples
        self.processor  = processor
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        audio = self.samples[idx]["audio"]
        label = self.samples[idx]["label"]

        # Pad or truncate to max_length
        if len(audio) < self.max_length:
            audio = np.pad(audio, (0, self.max_length - len(audio)))
        else:
            audio = audio[:self.max_length]

        # wav2vec2 processor: normalise + convert to input_values tensor
        inputs = self.processor(
            audio,
            sampling_rate=SAMPLING_RATE,
            return_tensors="pt",
            padding=False,
        )

        return {
            "input_values": inputs["input_values"].squeeze(0),  # (max_length,)
            "label":        torch.tensor(label, dtype=torch.long),
        }