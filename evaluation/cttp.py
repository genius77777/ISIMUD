import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoTokenizer, CLIPTextModelWithProjection

from models.ts_layers import TransformerStack, time_embedding

from .patchtst_modules import PatchEmbedding as CTTPPatchEmbedding


class CLIPTextEncoder(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.device = configs["device"]
        self.output_type = configs.get("output_type", "cls")
        path = configs["pretrain_model_path"]
        self.model = CLIPTextModelWithProjection.from_pretrained(path)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.max_length = self.model.config.max_position_embeddings

        self.model.requires_grad_(False)

        self.text_enc = nn.Sequential(
            nn.Linear(configs["pretrain_model_dim"], configs["textemb_hidden_dim"]),
            nn.LayerNorm(configs["textemb_hidden_dim"]),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(configs["textemb_hidden_dim"], configs["coemb_dim"]),
        )

    def forward(self, text):
        token_ids = self.tokenizer(text, padding=True, return_tensors="pt")["input_ids"]
        chunks = token_ids.to(self.device).split(self.max_length, dim=1)
        if self.output_type == "cls":
            embeddings = [self.model(input_ids=chunk).text_embeds for chunk in chunks]
        elif self.output_type == "all":
            embeddings = [
                torch.mean(self.model(input_ids=chunk).last_hidden_state, dim=1) for chunk in chunks
            ]
        else:
            raise ValueError(f"Unknown CTTP output type: {self.output_type}")
        return self.text_enc(torch.mean(torch.stack(embeddings), dim=0))


class CLIPModel_PatchTST(nn.Module):
    def __init__(self, configs):
        super().__init__()
        configs["text"]["device"] = configs["device"]
        configs["ts"]["device"] = configs["device"]
        self.text_enc = CLIPTextEncoder(configs["text"])
        self.ts_enc = PatchTST_MAE(configs["ts"])

    def get_ts_coemb(self, ts, mask=None):
        if ts.dim() == 2:
            ts = ts.unsqueeze(-1)
        return F.normalize(self.ts_enc(ts, mask), p=2, dim=-1)

    def get_text_coemb(self, text):
        return F.normalize(self.text_enc(text), p=2, dim=-1)


def _transformer(config):
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=config["d_model"],
        nhead=config["n_heads"],
        dim_feedforward=64,
        activation="gelu",
        batch_first=True,
    )
    return nn.TransformerEncoder(encoder_layer, num_layers=1)


class PatchTST_MAE(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.patch_encoder = PatchEncoder(configs)
        self.time_transformer = _transformer(configs)
        self.var_transformer = _transformer(configs)
        self.out_projector = nn.Linear(configs["d_model"], configs["coemb_dim"])

    def forward(self, ts, mask=None):
        batch_size, _, num_vars = ts.shape
        patches = self.patch_encoder(ts, mask)
        variables = self.time_transformer(patches)[:, :1, :].reshape(batch_size, num_vars, -1)
        pooled = self.var_transformer(variables)[:, :1, :].reshape(batch_size, -1)
        return self.out_projector(pooled)


class PatchEncoder(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.device = configs["device"]
        self.patch_embedding = CTTPPatchEmbedding(
            configs["d_model"],
            configs["patch_len"],
            1,
            configs["stride"],
            configs["padding"],
            configs["dropout"],
            use_instance_norm=configs.get("use_instance_norm", False),
        )
        self.encoder = TransformerStack(configs, configs["e_layers"])
        patch_seq_len = int((configs["seq_len"] - configs["patch_len"]) / configs["stride"] + 2)
        self.time_pos_emb = time_embedding(patch_seq_len, configs["d_model"], self.device)
        self.var_pos_emb = nn.Embedding(
            num_embeddings=configs["n_var"], embedding_dim=configs["d_model"]
        ).to(self.device)

    def forward(self, ts, mask=None):
        batch_size, length, num_vars = ts.shape
        channels = batch_size * num_vars
        ts = ts.permute(0, 2, 1).reshape(channels, 1, length)

        if mask is not None:
            mask = mask.squeeze(-1) if mask.dim() == 3 else mask
            mask = mask.unsqueeze(1).expand(-1, num_vars, -1).reshape(channels, length)

        ts_emb = self.patch_embedding(ts, mask)
        time_positions = self.time_pos_emb.expand((channels, -1, -1))
        variable_ids = torch.arange(num_vars).to(self.device)
        variable_positions = self.var_pos_emb(variable_ids)[None].expand(batch_size, -1, -1)
        variable_positions = variable_positions.reshape(channels, 1, -1)
        ts_emb += time_positions + variable_positions
        return self.encoder(ts_emb)
