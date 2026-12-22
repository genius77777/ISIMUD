import math

import torch
import torch.nn.functional as F
from torch import nn


def time_embedding(length, width, device):
    positions = torch.arange(length, device=device)[:, None]
    frequencies = 1 / torch.pow(10000.0, torch.arange(0, width, 2, device=device) / width)
    angles = positions * frequencies
    return torch.stack((angles.sin(), angles.cos()), dim=-1).reshape(1, length, width)


class SelfAttention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.query_projection = nn.Linear(width, width)
        self.key_projection = nn.Linear(width, width)
        self.value_projection = nn.Linear(width, width)
        self.out_projection = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs, mask):
        batch, length, width = inputs.shape
        shape = (batch, length, self.heads, width // self.heads)
        queries = self.query_projection(inputs).view(shape)
        keys = self.key_projection(inputs).view(shape)
        values = self.value_projection(inputs).view(shape)
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        if mask is not None:
            scores.masked_fill_(mask, -torch.inf)
        scale = 1.0 / math.sqrt(queries.size(-1))
        weights = self.dropout(torch.softmax(scale * scores, dim=-1))
        context = torch.einsum("bhls,bshd->blhd", weights, values)
        return self.out_projection(context.reshape(batch, length, width))


class TransformerLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, hidden = config["d_model"], config["d_ff"]
        self.attention = SelfAttention(width, config["n_heads"], config["dropout"])
        self.conv1 = nn.Conv1d(width, hidden, kernel_size=1)
        self.conv2 = nn.Conv1d(hidden, width, kernel_size=1)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.dropout = nn.Dropout(config["dropout"])
        self.activation = F.relu if config["activation"] == "relu" else F.gelu

    def forward(self, inputs, mask):
        residual = self.norm1(inputs + self.dropout(self.attention(inputs, mask)))
        hidden = self.dropout(self.activation(self.conv1(residual.transpose(1, 2))))
        return self.norm2(residual + self.dropout(self.conv2(hidden).transpose(1, 2)))


class TransformerStack(nn.Module):
    def __init__(self, config, depth):
        super().__init__()
        self.attn_layers = nn.ModuleList(TransformerLayer(config) for _ in range(depth))
        self.norm = nn.LayerNorm(config["d_model"])

    def forward(self, inputs, mask=None):
        for layer in self.attn_layers:
            inputs = layer(inputs, mask)
        return self.norm(inputs)
