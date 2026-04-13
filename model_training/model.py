# model.py
import torch
import torch.nn as nn
from transformers import AutoModel
import config

class AudioProjection(nn.Module):
    """
    Projects 29-dim audio vector to 128-dim representation.
    Two linear layers with ReLU — gives the model capacity to
    learn non-linear combinations of audio features.
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.AUDIO_INPUT_DIM, config.AUDIO_HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(config.AUDIO_HIDDEN_DIM, config.AUDIO_HIDDEN_DIM),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)   # (B, 128)


class MultimodalValenceModel(nn.Module):
    """
    Three-stream multimodal regression model.

    Stream 1 — Text  : mBERT [CLS] token → 768-dim
    Stream 2 — Audio : Linear projection  → 128-dim
    Stream 3 — Domain: Embedding          → 16-dim

    Fusion: concat [912-dim] → dropout → linear → relu
                             → dropout → linear → 1 output
    """
    def __init__(self):
        super().__init__()

        # ── Stream 1: Text encoder ─────────────────────────
        self.text_encoder = AutoModel.from_pretrained(config.TEXT_MODEL_NAME)

        # ── Stream 2: Audio projection ─────────────────────
        self.audio_projection = AudioProjection()

        # ── Stream 3: Domain embedding ─────────────────────
        self.domain_embedding = nn.Embedding(
            config.NUM_DOMAINS,
            config.DOMAIN_EMBED_DIM
        )

        # ── Fusion head ────────────────────────────────────
        self.fusion = nn.Sequential(
            nn.Dropout(config.DROPOUT_1),
            nn.Linear(config.FUSION_INPUT_DIM, config.FUSION_HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT_2),
            nn.Linear(config.FUSION_HIDDEN_DIM, 1)
            # No activation — raw float output for regression
        )

    def freeze_text_encoder(self):
        """Freeze all text encoder parameters."""
        for param in self.text_encoder.parameters():
            param.requires_grad = False
        print("Text encoder FROZEN")

    def unfreeze_text_encoder(self):
        """Unfreeze text encoder for fine-tuning."""
        for param in self.text_encoder.parameters():
            param.requires_grad = True
        print("Text encoder UNFROZEN — fine-tuning with lr=1e-5")

    def forward(self, input_ids, attention_mask, audio_features, domain):
        """
        Args:
            input_ids      : (B, 512)
            attention_mask : (B, 512)
            audio_features : (B, 29)
            domain         : (B,)
        Returns:
            predictions    : (B,) — z-scored valence
        """
        # Stream 1: extract [CLS] embedding from text encoder
        text_out     = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        # last_hidden_state[:, 0, :] = [CLS] token = sentence representation
        text_embed   = text_out.last_hidden_state[:, 0, :]  # (B, 768)

        # Stream 2: project audio
        audio_embed  = self.audio_projection(audio_features)  # (B, 128)

        # Stream 3: domain embedding
        domain_embed = self.domain_embedding(domain)           # (B, 16)

        # Fusion: concatenate all three streams
        fused = torch.cat([text_embed, audio_embed, domain_embed], dim=1)  # (B, 912)

        # Predict
        output = self.fusion(fused).squeeze(-1)  # (B,)

        return output