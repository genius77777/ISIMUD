import torch.nn.functional as F
from torch import nn

from .ts_layers import TransformerStack, time_embedding


class PatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len, dropout):
        super().__init__()
        self.patch_len = patch_len
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.patch_len)
        x = self.value_embedding(x)
        return self.dropout(x)


class MultiScaleTSEncoder(nn.Module):
    def __init__(self, config, patch_count):
        super().__init__()
        self.patch_len = config["patch_len"]
        self.patch_embedding = PatchEmbedding(config["d_model"], self.patch_len, config["dropout"])
        self.encoder = TransformerStack(config, config["e_layers"])
        self.time_positions = time_embedding(patch_count, config["d_model"], config["device"])

    @staticmethod
    def smooth(series, factor):
        if factor == 1:
            return series
        padded = F.pad(series.unsqueeze(1), (factor - 1, 0))
        return F.avg_pool1d(padded, kernel_size=factor, stride=1).squeeze(1)

    def encode_single_scale(self, series, mask):
        patches = self.patch_embedding(series)
        padding = mask.unfold(-1, self.patch_len, self.patch_len).amax(dim=-1) == 0
        return self.encoder(
            patches + self.time_positions[:, : patches.size(1)], padding[:, None, None, :]
        )


class MultiScaleTSDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.decoder = TransformerStack(config, config["d_layers"])
        self.patch_decoder = nn.Linear(config["d_model"], config["patch_len"])

    def forward_single_scale(self, embeddings):
        return self.patch_decoder(self.decoder(embeddings)).flatten(1)
