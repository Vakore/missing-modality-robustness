"""
Cross-modal attention fusion model.

Each modality is projected to a shared hidden size, the three projections are
combined with multi-head self-attention, and a small head predicts the
sentiment score. Input dimensions are passed in so the model adapts to
whatever feature sizes the extracted data actually has.
"""
import torch
import torch.nn as nn


class ModalityEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, x):
        return self.net(x)


class FusionModel(nn.Module):
    def __init__(self, text_dim, audio_dim, video_dim, hidden_dim=128, heads=4):
        super().__init__()
        self.text_enc = ModalityEncoder(text_dim, hidden_dim)
        self.audio_enc = ModalityEncoder(audio_dim, hidden_dim)
        self.video_enc = ModalityEncoder(video_dim, hidden_dim)

        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=heads, batch_first=True
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, text, audio, video):
        t = self.text_enc(text).unsqueeze(1)
        a = self.audio_enc(audio).unsqueeze(1)
        v = self.video_enc(video).unsqueeze(1)

        seq = torch.cat([t, a, v], dim=1)  # (batch, 3, hidden)
        attn_out, _ = self.attn(seq, seq, seq)
        pooled = attn_out.mean(dim=1)

        return self.head(pooled).squeeze(-1)
