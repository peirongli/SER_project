"""
Model Definitions
==================
Wav2Vec2-based SER models with MLP classification heads.

- Model A: facebook/wav2vec2-base-960h (English-pre-trained)
- Model B: TencentGameMate/chinese-wav2vec2-base (Chinese-pre-trained)
"""

import torch
import torch.nn as nn
from transformers import Wav2Vec2Model, Wav2Vec2Config

from config import (
    MODEL_A_NAME, MODEL_B_NAME,
    HIDDEN_SIZE, MLP_HIDDEN, MLP_DROPOUT, NUM_CLASSES,
    FREEZE_FEATURE_EXTRACTOR, FREEZE_ENCODER_LAYERS, DEVICE
)


class MLPClassificationHead(nn.Module):
    """
    Multi-Layer Perceptron classification head for emotion recognition.

    Architecture:
        Linear(hidden_size → mlp_hidden) → ReLU → Dropout → Linear(mlp_hidden → num_classes)
    """

    def __init__(
        self,
        input_size: int = HIDDEN_SIZE,
        hidden_size: int = MLP_HIDDEN,
        num_classes: int = NUM_CLASSES,
        dropout: float = MLP_DROPOUT,
    ):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, hidden_size)
        Returns:
            logits: Tensor of shape (batch_size, num_classes)
        """
        return self.classifier(x)


class Wav2Vec2EmotionClassifier(nn.Module):
    """
    Wav2Vec2 backbone + MLP classification head for SER.

    The backbone extracts frame-level features, which are mean-pooled
    to produce an utterance-level representation, then classified.
    """

    def __init__(
        self,
        model_name: str,
        num_classes: int = NUM_CLASSES,
        freeze_feature_extractor: bool = FREEZE_FEATURE_EXTRACTOR,
        freeze_encoder_layers: int = FREEZE_ENCODER_LAYERS,
    ):
        super().__init__()
        self.model_name = model_name

        # Load pre-trained Wav2Vec2 backbone
        print(f"[INFO] Loading pre-trained model: {model_name}")
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name)
        
        # CRITICAL FIX: Disable mask_time_prob to prevent NaN during fine-tuning
        # This is a known issue with wav2vec2-base-960h during fine-tuning
        self.wav2vec2.config.mask_time_prob = 0.0
        self.wav2vec2.config.mask_feature_prob = 0.0
        
        hidden_size = self.wav2vec2.config.hidden_size

        # Classification head
        self.classifier = MLPClassificationHead(
            input_size=hidden_size,
            num_classes=num_classes,
        )

        # Freeze strategies
        if freeze_feature_extractor:
            self._freeze_feature_extractor()
        if freeze_encoder_layers > 0:
            self._freeze_encoder_layers(freeze_encoder_layers)

        # Count parameters
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[INFO] Model '{model_name}' loaded:")
        print(f"  Total params:     {total:,}")
        print(f"  Trainable params: {trainable:,}")
        print(f"  Frozen params:    {total - trainable:,}")

    def _freeze_feature_extractor(self):
        """Freeze the CNN feature extractor layers of Wav2Vec2."""
        for param in self.wav2vec2.feature_extractor.parameters():
            param.requires_grad = False
        print("[INFO] Feature extractor (CNN) frozen.")

    def _freeze_encoder_layers(self, num_layers: int):
        """Freeze the first `num_layers` transformer encoder layers."""
        total_layers = len(self.wav2vec2.encoder.layers)
        num_layers = min(num_layers, total_layers)
        for i in range(num_layers):
            for param in self.wav2vec2.encoder.layers[i].parameters():
                param.requires_grad = False
        print(f"[INFO] First {num_layers}/{total_layers} encoder layers frozen.")

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            waveform: Raw audio tensor of shape (batch_size, seq_length)

        Returns:
            logits: Classification logits of shape (batch_size, num_classes)
        """
        # Extract features from Wav2Vec2
        outputs = self.wav2vec2(waveform)
        hidden_states = outputs.last_hidden_state  # (batch, time, hidden_size)

        # Mean pooling over time dimension → utterance-level embedding
        pooled = hidden_states.mean(dim=1)  # (batch, hidden_size)

        # Classify
        logits = self.classifier(pooled)  # (batch, num_classes)

        return logits


# ============================================================
# Model Factory
# ============================================================
def build_model(model_key: str = "A", device=DEVICE) -> Wav2Vec2EmotionClassifier:
    """
    Build a Wav2Vec2 Emotion Classifier.

    Args:
        model_key: "A" for English-pre-trained, "B" for Chinese-pre-trained
        device: torch device

    Returns:
        Wav2Vec2EmotionClassifier on the specified device
    """
    model_name = MODEL_A_NAME if model_key.upper() == "A" else MODEL_B_NAME
    model = Wav2Vec2EmotionClassifier(model_name=model_name)
    return model.to(device)


def get_model_display_name(model_key: str) -> str:
    """Human-readable model name for display."""
    if model_key.upper() == "A":
        return "wav2vec2-base-960h (EN)"
    else:
        return "chinese-wav2vec2-base (ZH)"


# ============================================================
# Quick Test
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Model Architecture Test")
    print("=" * 60)

    # Test with a dummy input
    batch_size = 2
    seq_length = 16000 * 3  # 3 seconds at 16kHz

    dummy_input = torch.randn(batch_size, seq_length).to(DEVICE)

    for key in ["A", "B"]:
        print(f"\n--- Building Model {key} ---")
        try:
            model = build_model(key)
            logits = model(dummy_input)
            print(f"  Input shape:  {dummy_input.shape}")
            print(f"  Output shape: {logits.shape}")
            print(f"  ✅ Model {key} forward pass OK")
        except Exception as e:
            print(f"  ⚠️ Model {key} failed: {e}")
            print(f"  (Model may need to be downloaded first)")
