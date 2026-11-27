import torch
from torch import nn
from torch.nn import functional as F

from config import DNA_VOCAB, PAD_ID


class SinusoidalPositionEncoding(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        frequencies = 10000.0 ** (-torch.arange(0, dimension, 2, dtype=torch.float32) / dimension)
        self.register_buffer('frequencies', frequencies, persistent=False)

    def forward(self, positions):
        angles = positions.float()[..., None] * self.frequencies
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.attn_dim or config.hidden_dim
        self.heads, self.head_dim = config.num_head, width // config.num_head
        self.query = nn.Linear(config.hidden_dim, width)
        self.key = nn.Linear(config.hidden_dim, width)
        self.value = nn.Linear(config.hidden_dim, width)
        self.output = nn.Linear(width, config.hidden_dim)
        self.dropout = config.dropout

    def forward(self, queries, keys, query_mask, key_mask):
        def project(layer, values):
            return layer(values).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

        q, k, v = project(self.query, queries), project(self.key, keys), project(self.value, keys)
        has_keys = key_mask.any(-1, keepdim=True)
        # Fully masked flanks must produce finite attention and a zero update.
        key_mask = key_mask | ~has_keys
        update = F.scaled_dot_product_attention(
            q, k, v, attn_mask=key_mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.output(update.transpose(1, 2).flatten(-2)) * (query_mask & has_keys)[..., None]


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = Attention(config)
        self.norm1 = nn.LayerNorm(config.hidden_dim)
        self.norm2 = nn.LayerNorm(config.hidden_dim)
        self.ffn = nn.Sequential(nn.Linear(config.hidden_dim, config.ffn_dim), nn.GELU(),
                                 nn.Dropout(config.dropout), nn.Linear(config.ffn_dim, config.hidden_dim))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, values, mask, context=None, context_mask=None):
        normalized = self.norm1(values) * mask[..., None]
        if context is None:
            keys, key_mask = normalized, mask
        else:
            keys, key_mask = self.norm1(context) * context_mask[..., None], context_mask
        update = self.attention(normalized, keys, mask, key_mask)
        values = (values + self.dropout(update)) * mask[..., None]
        return (values + self.dropout(self.ffn(self.norm2(values)))) * mask[..., None]


class MaskedAttentionPool(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.score = nn.Linear(dimension, 1)

    def forward(self, values, mask):
        scores = self.score(values).squeeze(-1)
        weights = scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(-1) * mask
        return torch.sum(values * weights[..., None], dim=1)


class SequenceEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.convolutions = nn.ModuleList([nn.Conv1d(config.embedding_dim, config.cnn_channels, size, padding=size // 2)
                                          for size in (3, 7, 15)])
        self.project = nn.Linear(3 * config.cnn_channels, config.hidden_dim)
        self.position = SinusoidalPositionEncoding(config.position_dim)
        self.position_projection = nn.Linear(config.position_dim, config.hidden_dim, bias=False)
        self.layers = nn.ModuleList(TransformerBlock(config) for _ in range(config.global_layers))
        self.norm = nn.LayerNorm(config.hidden_dim)

    def forward(self, embeddings, mask, positions):
        embeddings = embeddings * mask[..., None]
        convolution_input = embeddings.transpose(1, 2).contiguous()
        outputs = [F.gelu(layer(convolution_input).transpose(1, 2).contiguous()) for layer in self.convolutions]
        values = self.project(torch.cat(outputs, dim=-1)) * mask[..., None]
        features = self.position(positions).to(values.dtype)
        values = (values + self.position_projection(features)) * mask[..., None]
        for layer in self.layers:
            values = layer(values, mask)
        return self.norm(values) * mask[..., None]


class CrossAttentionEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.flank_position = SinusoidalPositionEncoding(config.position_dim)
        self.project = nn.Linear(4 + config.position_dim, config.hidden_dim)
        self.cross_attention = TransformerBlock(config)
        self.local_pool = MaskedAttentionPool(config.hidden_dim)
        self.pair = nn.Sequential(nn.Linear(4 * config.hidden_dim, config.local_feature_dim),
                                  nn.GELU(), nn.Dropout(config.dropout))

    def _embed(self, bases, mask):
        positions = torch.arange(bases.shape[1], device=bases.device)
        features = self.flank_position(positions).to(bases.dtype)
        return self.project(torch.cat((bases, features.expand(len(bases), -1, -1)), -1)) * mask[..., None]

    def forward(self, up, down):
        up_bases, up_mask = up
        down_bases, down_mask = down
        left = self._embed(up_bases, up_mask)
        right = self._embed(down_bases, down_mask)
        updated_left = self.cross_attention(left, up_mask, right, down_mask)
        updated_right = self.cross_attention(right, down_mask, left, up_mask)
        u = self.local_pool(updated_left, up_mask)
        d = self.local_pool(updated_right, down_mask)
        values = self.pair(torch.cat((u, d, (u - d).abs(), u * d), -1))
        return values * (up_mask.any(-1) | down_mask.any(-1))[:, None]


class InteractionFusionHead(nn.Module):
    """Compare learned global/local projections before binary classification."""
    def __init__(self, config):
        super().__init__()
        dimension = config.local_feature_dim
        self.global_project = nn.Sequential(nn.Linear(config.hidden_dim, dimension), nn.GELU(),
                                            nn.LayerNorm(dimension))
        self.local_project = nn.Sequential(nn.Linear(config.local_feature_dim, dimension), nn.GELU(),
                                           nn.LayerNorm(dimension))
        self.output = nn.Sequential(nn.Linear(4 * dimension, 2 * dimension), nn.GELU(),
                                    nn.Dropout(config.dropout), nn.Linear(2 * dimension, 2))

    def forward(self, global_features, local_features):
        global_values = self.global_project(global_features)
        local_values = self.local_project(local_features)
        interactions = torch.cat((global_values, local_values,
                                  (global_values - local_values).abs(),
                                  global_values * local_values), -1)
        return self.output(interactions)


class CircFormer(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden, local = config.hidden_dim, config.local_feature_dim
        self.embedding = nn.Embedding(len(DNA_VOCAB), config.embedding_dim, padding_idx=PAD_ID)
        self.global_encoder = SequenceEncoder(config)
        self.global_pool = MaskedAttentionPool(hidden)
        self.window_layers = nn.ModuleList(TransformerBlock(config) for _ in range(config.window_layers))
        self.window_norm = nn.LayerNorm(hidden)
        self.global_norm = nn.LayerNorm(hidden)
        self.cross_encoder = CrossAttentionEncoder(config)
        self.pair_norm = nn.LayerNorm(local)
        self.classifier = InteractionFusionHead(config)
        self.global_head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                         nn.Dropout(config.dropout), nn.Linear(hidden, 2))
        self.local_head = nn.Sequential(nn.Linear(local, local), nn.GELU(),
                                        nn.Dropout(config.dropout), nn.Linear(local, 2))

    def forward(self, main, up, down, return_heads=False):
        tokens, mask, positions = main
        encoded = self.global_encoder(self.embedding(tokens), mask, positions)
        window = self.global_pool(encoded, mask).unsqueeze(1)
        # Keep the learned window transform. Pooling one window is the identity.
        window_mask = torch.ones_like(mask[:, :1])
        for layer in self.window_layers:
            window = layer(window, window_mask)
        global_features = self.global_norm(self.window_norm(window[:, 0]))
        local_features = self.pair_norm(self.cross_encoder(up, down))
        fusion = self.classifier(global_features, local_features)
        if return_heads:
            return {'fusion': fusion, 'global': self.global_head(global_features),
                    'local': self.local_head(local_features)}
        return fusion
