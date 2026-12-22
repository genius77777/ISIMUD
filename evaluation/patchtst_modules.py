import math

import torch
import torch.nn.functional as F
from torch import nn


class PatchEmbedding(nn.Module):
    def __init__(
        self, d_model, patch_len, n_var, stride, padding, dropout, use_instance_norm=False
    ):
        super().__init__()

        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        self.use_instance_norm = use_instance_norm
        if self.use_instance_norm:
            self.instance_norm = nn.InstanceNorm1d(n_var, affine=False, track_running_stats=False)

        self.value_embedding = nn.Linear(patch_len * n_var, d_model, bias=False)
        self.position_embedding = PositionalEmbedding(d_model)
        self.mask_embedding = nn.Embedding(2, d_model)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _masked_normalize(x, mask):
        valid = mask.unsqueeze(1)
        count = valid.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mean = (x * valid).sum(dim=-1, keepdim=True) / count
        variance = ((x - mean) * valid).pow(2).sum(dim=-1, keepdim=True) / count
        return ((x - mean) / torch.sqrt(variance + 1e-6)) * valid

    def forward(self, x, mask=None):
        if mask is not None and mask.dim() == 3:
            mask = mask.squeeze(-1)
        if self.use_instance_norm:
            if mask is None:
                x = self.instance_norm(x)
            else:
                mask = mask.to(x.device, dtype=x.dtype)
                x = self._masked_normalize(x, mask)

        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        batch_size, num_vars, patch_count, patch_len = x.shape
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.reshape(batch_size, patch_count, patch_len * num_vars)
        x = self.value_embedding(x) + self.position_embedding(x)

        if mask is not None:
            mask = F.pad(
                mask.float(), (0, self.padding_patch_layer.padding[1]), mode="constant", value=0
            )
            mask = mask.unfold(dimension=-1, size=self.patch_len, step=self.stride)
            valid_patches = (mask.sum(dim=-1) > 0).long()
            x = x + self.mask_embedding(valid_patches)
        return self.dropout(x)


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()

        pe = torch.zeros(max_len, d_model).float()

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.pe[:, : x.size(1)]
