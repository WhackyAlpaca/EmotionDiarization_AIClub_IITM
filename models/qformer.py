import torch
import torch.nn as nn


class CausalQFormerBridge(nn.Module):
    def __init__(self, ecapa_dim, n_queries=32, q_dim=768, hidden_dim=1024, n_heads=8, n_layers=2, dropout=0.1):
        super().__init__()
        self.n_queries = n_queries
        self.q_dim = q_dim
        self.query_tokens = nn.Parameter(torch.randn(1, n_queries, q_dim))
        self.input_proj = nn.Linear(ecapa_dim, q_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, 10000, q_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=q_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def create_streaming_causal_mask(self, n_queries, n_features, device):
        seq_len = n_queries + n_features
        mask = torch.zeros(seq_len, seq_len, device=device)
        query_mask = torch.triu(
            torch.ones(n_queries, n_queries, device=device) * float("-inf"),
            diagonal=1,
        )
        mask[:n_queries, :n_queries] = query_mask
        for q_idx in range(n_queries):
            max_feature_idx = int((q_idx + 1) * n_features / n_queries)
            if max_feature_idx < n_features:
                mask[q_idx, n_queries + max_feature_idx :] = float("-inf")
        feat_mask = torch.triu(
            torch.ones(n_features, n_features, device=device) * float("-inf"),
            diagonal=1,
        )
        mask[n_queries:, n_queries:] = feat_mask
        mask[n_queries:, :n_queries] = float("-inf")
        return mask

    def forward(self, acoustic_feats):
        B, T, D = acoustic_feats.shape
        feats = self.input_proj(acoustic_feats)
        pos_emb = self.pos_embedding[:, :T, :]
        feats = feats + pos_emb
        queries = self.query_tokens.expand(B, -1, -1)
        combined = torch.cat([queries, feats], dim=1)
        mask = self.create_streaming_causal_mask(self.n_queries, T, combined.device)
        out = self.transformer(combined, mask=mask)
        q_out = out[:, : self.n_queries, :]
        q_pooled = self.pool(q_out.transpose(1, 2)).squeeze(-1)
        return q_out, q_pooled
