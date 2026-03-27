import torch.nn as nn
import torch.nn.functional as F


class EmotionProjectionHead(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim=512, dropout=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, x):
        return F.normalize(self.mlp(x), dim=-1)
