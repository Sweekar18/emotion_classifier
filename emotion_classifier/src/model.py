# src/model.py
"""
Wav2Vec2 + lightweight classification head for emotion recognition.
Strategy: freeze the feature extractor (CNN layers), fine-tune the
transformer layers + classification head. Good balance of speed vs
accuracy on M1 MPS.
"""

import torch
import torch.nn as nn
from transformers import Wav2Vec2Model


class EmotionClassifier(nn.Module):
    """
    Wav2Vec2 encoder with mean-pooling and a 2-layer MLP classifier.

    Architecture:
        Wav2Vec2 transformer (12 layers, 768 hidden) — partially frozen
        → mean pool over time dimension
        → LayerNorm
        → Linear(768, 256) + GELU + Dropout
        → Linear(256, n_classes)
    """

    def __init__(
        self,
        n_classes: int = 4,
        model_name: str = "facebook/wav2vec2-base",
        freeze_feature_extractor: bool = True,
        freeze_transformer_layers: int = 8,  # freeze bottom 8 of 12 layers
        dropout: float = 0.3,
    ):
        super().__init__()

        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name)

        # Freeze CNN feature extractor (always — it's a fixed spectrogram-like transform)
        if freeze_feature_extractor:
            for param in self.wav2vec2.feature_extractor.parameters():
                param.requires_grad = False
            print("✓ Feature extractor frozen")

        # Freeze bottom N transformer layers (fine-tune only top layers)
        for i, layer in enumerate(self.wav2vec2.encoder.layers):
            if i < freeze_transformer_layers:
                for param in layer.parameters():
                    param.requires_grad = False
        print(f"✓ Transformer layers 0–{freeze_transformer_layers-1} frozen")
        print(f"✓ Fine-tuning layers {freeze_transformer_layers}–11 + classifier head")

        hidden_size = self.wav2vec2.config.hidden_size  # 768

        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )

        # Count trainable params
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in self.parameters())
        print(f"✓ Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_values: (batch, sequence_length) raw waveform
        Returns:
            logits: (batch, n_classes)
        """
        outputs = self.wav2vec2(input_values=input_values)
        # outputs.last_hidden_state: (batch, time_steps, 768)

        # Mean pool over time dimension → (batch, 768)
        pooled = outputs.last_hidden_state.mean(dim=1)

        logits = self.classifier(pooled)
        return logits