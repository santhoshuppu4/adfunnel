"""CTR models over one shared id space: LR, FM, DeepFM and DCN-v2.

All models take ``x``: int64 [batch, n_fields] global feature ids and return
logits [batch]. Probabilities are ``sigmoid(logits)``.
"""
from __future__ import annotations

import torch
from torch import nn


class FeaturesLinear(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.w = nn.Embedding(vocab_size, 1)
        self.bias = nn.Parameter(torch.zeros(1))
        nn.init.zeros_(self.w.weight)

    def forward(self, x):
        return self.w(x).sum(dim=(1, 2)) + self.bias


class FMInteraction(nn.Module):
    """Second-order term: sum_{i<j} <e_i, e_j> computed in O(n k)."""

    def forward(self, e):  # e: [B, F, K]
        square_of_sum = e.sum(dim=1).pow(2)
        sum_of_square = e.pow(2).sum(dim=1)
        return 0.5 * (square_of_sum - sum_of_square).sum(dim=1)


def mlp(in_dim: int, hidden: list[int], dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    for h in hidden:
        layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
        in_dim = h
    return nn.Sequential(*layers)


class LR(nn.Module):
    def __init__(self, vocab_size: int, n_fields: int, **_):
        super().__init__()
        self.linear = FeaturesLinear(vocab_size)

    def forward(self, x):
        return self.linear(x)


class FM(nn.Module):
    def __init__(self, vocab_size: int, n_fields: int, embed_dim: int = 16, **_):
        super().__init__()
        self.linear = FeaturesLinear(vocab_size)
        self.embed = nn.Embedding(vocab_size, embed_dim)
        nn.init.normal_(self.embed.weight, std=1e-3)
        self.fm = FMInteraction()

    def forward(self, x):
        return self.linear(x) + self.fm(self.embed(x))


class DeepFM(nn.Module):
    """FM for low-order crosses plus an MLP on the same embeddings for high-order ones."""

    def __init__(self, vocab_size: int, n_fields: int, embed_dim: int = 16,
                 hidden: tuple[int, ...] = (256, 128), dropout: float = 0.1, **_):
        super().__init__()
        self.linear = FeaturesLinear(vocab_size)
        self.embed = nn.Embedding(vocab_size, embed_dim)
        nn.init.normal_(self.embed.weight, std=1e-3)
        self.fm = FMInteraction()
        self.deep = mlp(n_fields * embed_dim, list(hidden), dropout)
        self.out = nn.Linear(hidden[-1], 1)

    def forward(self, x):
        e = self.embed(x)
        deep = self.out(self.deep(e.flatten(1))).squeeze(1)
        return self.linear(x) + self.fm(e) + deep


class CrossLayerV2(nn.Module):
    """DCN-v2 cross layer: x_{l+1} = x0 * (W x_l + b) + x_l."""

    def __init__(self, dim: int):
        super().__init__()
        self.lin = nn.Linear(dim, dim)

    def forward(self, x0, xl):
        return x0 * self.lin(xl) + xl


class DCNv2(nn.Module):
    """Explicit bounded-degree crosses (cross network) in parallel with an MLP."""

    def __init__(self, vocab_size: int, n_fields: int, embed_dim: int = 16, n_cross: int = 3,
                 hidden: tuple[int, ...] = (256, 128), dropout: float = 0.1, **_):
        super().__init__()
        dim = n_fields * embed_dim
        self.embed = nn.Embedding(vocab_size, embed_dim)
        nn.init.normal_(self.embed.weight, std=1e-3)
        self.cross = nn.ModuleList(CrossLayerV2(dim) for _ in range(n_cross))
        self.deep = mlp(dim, list(hidden), dropout)
        self.out = nn.Linear(dim + hidden[-1], 1)

    def forward(self, x):
        x0 = self.embed(x).flatten(1)
        xl = x0
        for layer in self.cross:
            xl = layer(x0, xl)
        return self.out(torch.cat([xl, self.deep(x0)], dim=1)).squeeze(1)


MODELS = {"lr": LR, "fm": FM, "deepfm": DeepFM, "dcnv2": DCNv2}


def build_model(name: str, vocab_size: int, n_fields: int, **kwargs) -> nn.Module:
    try:
        cls = MODELS[name]
    except KeyError:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}") from None
    return cls(vocab_size=vocab_size, n_fields=n_fields, **kwargs)
