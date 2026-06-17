# src/predict.py
"""
Inference script — pass any .wav file and get emotion prediction.
Usage: python predict.py --audio path/to/file.wav
"""

import argparse
import torch
import numpy as np
import librosa
from transformers import Wav2Vec2Processor
from model import EmotionClassifier
from dataset import LABEL_TO_EMOTION, SAMPLING_RATE, MAX_LENGTH

CHECKPOINT = "../checkpoints/best_model.pt"
MODEL_NAME  = "facebook/wav2vec2-base"


def predict(audio_path: str) -> dict:
    # ── Device ──────────────────────────────────────────────────────────
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # ── Load model ──────────────────────────────────────────────────────
    model = EmotionClassifier(n_classes=4, model_name=MODEL_NAME)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.to(device).eval()

    processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)

    # ── Load audio ──────────────────────────────────────────────────────
    audio, sr = librosa.load(audio_path, sr=SAMPLING_RATE, mono=True)

    # Pad or truncate
    if len(audio) < MAX_LENGTH:
        audio = np.pad(audio, (0, MAX_LENGTH - len(audio)))
    else:
        audio = audio[:MAX_LENGTH]

    # ── Preprocess ──────────────────────────────────────────────────────
    inputs = processor(
        audio.astype(np.float32),
        sampling_rate=SAMPLING_RATE,
        return_tensors="pt",
        padding=False,
    )
    input_values = inputs["input_values"].to(device)

    # ── Inference ───────────────────────────────────────────────────────
    with torch.no_grad():
        logits = model(input_values)
        probs  = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        pred   = int(probs.argmax())

    result = {
        "predicted_emotion": LABEL_TO_EMOTION[pred],
        "confidence":        float(probs[pred]),
        "all_probabilities": {
            LABEL_TO_EMOTION[i]: float(probs[i]) for i in range(4)
        },
    }

    print(f"\nAudio: {audio_path}")
    print(f"Predicted Emotion : {result['predicted_emotion'].upper()}")
    print(f"Confidence        : {result['confidence']:.1%}")
    print(f"All probabilities : {result['all_probabilities']}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True, help="Path to .wav file")
    args = parser.parse_args()
    predict(args.audio)