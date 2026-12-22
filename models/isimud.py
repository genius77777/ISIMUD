import itertools
import math

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from models.ts_encoder_decoder import MultiScaleTSDecoder, MultiScaleTSEncoder
from samplers import FlowMatchingSampler, MaskedDiffusionSampler


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(t_freq)


class ISIMUD(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.device = configs["device"]

        self.max_text_len = configs["max_text_len"]
        self.block_size = configs["block_size"]
        self.block_steps = configs["block_steps"]
        self.num_steps = configs["num_steps"]
        if min(self.max_text_len, self.block_size, self.block_steps) < 1:
            raise ValueError("max_text_len, block_size and block_steps must be positive")
        if self.max_text_len % self.block_size:
            raise ValueError("max_text_len must be divisible by block_size")
        self.num_blocks = self.max_text_len // self.block_size
        if self.num_steps < 2:
            raise ValueError("num_steps must provide at least two Euler time points")

        ts = {**configs["ts"], "device": self.device}
        pad_length, patch_len = configs["pad_length"], ts["patch_len"]
        if patch_len < 1 or pad_length < 1 or pad_length % patch_len:
            raise ValueError("pad_length must be a positive multiple of ts.patch_len")
        patch_count = pad_length // patch_len
        self.ms_ts_encoder = MultiScaleTSEncoder(ts, patch_count).to(self.device).float()
        self.ms_ts_decoder = MultiScaleTSDecoder(ts).to(self.device).float()

        self.scale_factors = ts["scale_factors"]
        if not self.scale_factors or min(self.scale_factors) < 1:
            raise ValueError("ts.scale_factors must contain positive pooling sizes")
        self.num_scales = len(self.scale_factors)

        self.condition_noise_std = configs.get("condition_noise_std", 0.1)
        if self.condition_noise_std < 0:
            raise ValueError("condition_noise_std must be nonnegative")

        self.tokenizer = AutoTokenizer.from_pretrained(configs["backbone"], trust_remote_code=True)
        self.backbone = AutoModelForCausalLM.from_pretrained(
            configs["backbone"], trust_remote_code=True, torch_dtype=torch.bfloat16
        ).to(self.device)
        self.backbone.config.fuse_cross_entropy = False
        if self.backbone.model.embed_tokens.weight.shape[1] != ts["d_model"]:
            raise ValueError("SDAR embedding size must match ts.d_model")
        self.ts_sampler = FlowMatchingSampler()
        self.dlm_sampler = MaskedDiffusionSampler()
        self.diffusion_step_embenc = TimestepEmbedder(ts["d_model"]).to(self.device).float()
        self.generation_instruction = "Generate the time series given the caption."
        self.caption_instruction = "Caption the given time series."
        self.ce_loss = nn.CrossEntropyLoss(reduction="none")

    def _window_stats(self, batch):
        mask = batch["hist_pad_mask"].to(self.device).float()
        mean = batch["mean"].to(self.device).float()
        std = batch["std"].to(self.device).float()
        return mask, mean, std

    def _normalized_series(self, batch):
        series = batch["hist_ts"].to(self.device).float()
        mask, mean, std = self._window_stats(batch)
        return (series - mean) / std * mask, mask

    def _embed_tokens(self, token_ids):
        return self.backbone.model.embed_tokens(token_ids)

    def _instruction_embedding(self, instruction, batch_size):
        task_ids = self.tokenizer([instruction], return_tensors="pt")["input_ids"].to(self.device)
        task_ids = task_ids.expand(batch_size, task_ids.shape[1])
        return self._embed_tokens(task_ids).to(torch.bfloat16)

    def _caption_ids(self, captions):
        ids = self.tokenizer(captions, return_tensors="pt", padding=True)["input_ids"].to(
            self.device
        )
        padding = self.max_text_len - ids.shape[1]
        if padding > 0:
            return nn.functional.pad(ids, (0, padding), value=self.tokenizer.eos_token_id)
        return ids[:, : self.max_text_len]

    def _scale_condition(self, target, mask, scale_idx):
        if not self.training or scale_idx == self.num_scales - 1 or self.condition_noise_std == 0:
            return target
        std = torch.empty(1, device=target.device).uniform_(0.0, self.condition_noise_std).item()
        if std == 0:
            return target
        return (target + torch.randn_like(target) * std) * mask

    def _encode_series(self, series, mask):
        return self.ms_ts_encoder.encode_single_scale(series, mask).to(torch.bfloat16)

    def _caption_condition(self, series, mask):
        finest = self.ms_ts_encoder.smooth(series, self.scale_factors[-1])
        return self._encode_series(finest, mask)

    def _caption_layout(self, instruction, series, current_block):
        batch_size, task_len = instruction.shape[:2]
        clean_start = task_len + series.shape[1]
        noisy_start = clean_start + self.max_text_len
        total_len = noisy_start + self.max_text_len
        mask = torch.zeros((total_len, total_len), device=self.device)
        mask[:task_len, :task_len] = 1
        mask[task_len:clean_start, :clean_start] = 1

        for block_idx in range(current_block + 1):
            offset = block_idx * self.block_size
            clean = clean_start + offset
            noisy = slice(noisy_start + offset, noisy_start + offset + self.block_size)
            mask[noisy, :clean] = 1
            mask[noisy, noisy] = 1
            if block_idx < current_block:
                end = clean + self.block_size
                mask[clean:end, :end] = 1

        attention = mask.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1, -1)
        return attention, slice(noisy_start, total_len)

    def _generation_layout(self, instruction, caption, clean_scales, noisy_scales):
        batch_size, task_len = instruction.shape[:2]
        text_start = task_len + 1
        text_end = text_start + caption.shape[1]
        clean_start = text_end
        noisy_start = clean_start + sum(emb.shape[1] for emb in clean_scales)
        total_len = noisy_start + sum(emb.shape[1] for emb in noisy_scales)
        mask = torch.zeros((total_len, total_len), device=self.device)
        mask[:task_len, :task_len] = 1
        mask[task_len, task_len] = 1
        for start in range(text_start, text_end, self.block_size):
            end = min(start + self.block_size, text_end)
            mask[start:end, :end] = 1

        noisy_slices = []
        for clean_emb, noisy_emb in zip(clean_scales, noisy_scales, strict=True):
            clean = slice(clean_start, clean_start + clean_emb.shape[1])
            noisy = slice(noisy_start, noisy_start + noisy_emb.shape[1])
            mask[clean, : clean.stop] = 1
            mask[noisy, :clean_start] = 1
            mask[noisy, noisy] = 1
            noisy_slices.append(noisy)
            clean_start, noisy_start = clean.stop, noisy.stop

        attention = mask.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1, -1)
        return attention, noisy_slices

    def _generation_hidden(self, instruction, time, caption, clean_scales, noisy_scales, attention):
        embeddings = torch.cat([instruction, time, caption, *clean_scales, *noisy_scales], dim=1)
        output = self.backbone(
            inputs_embeds=embeddings, attention_mask=attention, output_hidden_states=True
        )
        return output.hidden_states[-1]

    def _caption_logits(self, instruction, series, clean_caption, noisy_caption, attention):
        embeddings = torch.cat([instruction, series, clean_caption, noisy_caption], dim=1)
        return self.backbone(inputs_embeds=embeddings, attention_mask=attention).logits

    def generation_loss(self, batch, t_ts):
        series, mask = self._normalized_series(batch)
        batch_size = series.shape[0]
        instruction = self._instruction_embedding(self.generation_instruction, batch_size)
        time = self.diffusion_step_embenc(t_ts)[:, None].to(torch.bfloat16)
        caption = self._embed_tokens(self._caption_ids(batch["hist_cap"]))

        targets = [self.ms_ts_encoder.smooth(series, factor) for factor in self.scale_factors]
        noises, noisy_scales, clean_scales = [], [], []
        for scale_idx, target in enumerate(targets):
            noise = torch.randn_like(target)
            noisy = self.ts_sampler.forward(target, t_ts, noise) * mask
            noisy_scales.append(self._encode_series(noisy, mask))
            condition = self._scale_condition(target, mask, scale_idx)
            clean_scales.append(self._encode_series(condition, mask))
            noises.append(noise)

        attention, noisy_slices = self._generation_layout(
            instruction, caption, clean_scales, noisy_scales
        )
        hidden = self._generation_hidden(
            instruction, time, caption, clean_scales, noisy_scales, attention
        )
        scale_losses = []
        for target, noise, positions in zip(targets, noises, noisy_slices, strict=True):
            prediction = self.ms_ts_decoder.forward_single_scale(hidden[:, positions].float())
            velocity = target.float() - noise.float()
            residual = (velocity - prediction) * mask
            scale_losses.append((residual**2).mean())
        return sum(scale_losses) / len(scale_losses)

    def captioning_loss(self, batch, t_text):
        series, mask = self._normalized_series(batch)
        instruction = self._instruction_embedding(self.caption_instruction, series.shape[0])
        caption_ids = self._caption_ids(batch["hist_cap"])
        masked_ids, mask_probability = self.dlm_sampler.forward_block(
            caption_ids, t_text, self.tokenizer.mask_token_id, block_steps=self.block_steps
        )
        noisy_caption = self._embed_tokens(masked_ids)
        clean_caption = self._embed_tokens(caption_ids)
        condition = self._caption_condition(series, mask)
        attention, positions = self._caption_layout(instruction, condition, self.num_blocks - 1)
        logits = self._caption_logits(
            instruction, condition, clean_caption, noisy_caption, attention
        )
        text_logits = logits[:, positions].float()

        masked = masked_ids == self.tokenizer.mask_token_id
        count = masked.sum()
        if count > 0:
            loss = self.ce_loss(text_logits[masked], caption_ids[masked].long())
            loss = loss / mask_probability[masked].float()
            return loss.sum() / count
        return text_logits[:, :0].sum()

    def forward(self, batch, task):
        batch_size = len(batch["hist_ts"])
        if task == "generation":
            times = torch.rand(batch_size, device=self.device)
            return self.generation_loss(batch, times)
        if task == "captioning":
            times = torch.randint(0, self.block_steps, [batch_size], device=self.device)
            return self.captioning_loss(batch, times)
        raise ValueError(f"Unknown task: {task}")

    @torch.no_grad()
    def generate_series(self, batch):
        mask, mean, std = self._window_stats(batch)
        batch_size, series_len = mask.shape
        instruction = self._instruction_embedding(self.generation_instruction, batch_size)
        caption = self._embed_tokens(self._caption_ids(batch["hist_cap"]))

        patch_count = series_len // self.ms_ts_encoder.patch_len
        empty_scales = [
            torch.zeros(
                batch_size,
                patch_count,
                instruction.shape[-1],
                device=self.device,
                dtype=torch.bfloat16,
            )
            for _ in range(self.num_scales)
        ]
        clean_scales = empty_scales.copy()
        attention, noisy_slices = self._generation_layout(
            instruction, caption, clean_scales, empty_scales
        )

        time_grid = torch.linspace(0.0, 1.0, self.num_steps, device=self.device)
        for scale_idx, positions in enumerate(noisy_slices):
            series = torch.randn(batch_size, series_len, device=self.device).float() * mask
            noisy_scales = empty_scales.copy()
            for current_time, next_time in itertools.pairwise(time_grid):
                time = self.diffusion_step_embenc(current_time.expand(batch_size))
                time = time[:, None].to(torch.bfloat16)
                noisy_scales[scale_idx] = self._encode_series(series, mask)
                hidden = self._generation_hidden(
                    instruction, time, caption, clean_scales, noisy_scales, attention
                )
                velocity = self.ms_ts_decoder.forward_single_scale(hidden[:, positions].float())
                series = self.ts_sampler.reverse(series, velocity, next_time - current_time) * mask
            if scale_idx + 1 < self.num_scales:
                clean_scales[scale_idx] = self._encode_series(series, mask)

        return (series * std + mean) * mask

    @torch.no_grad()
    def generate_caption(self, batch):
        series, mask = self._normalized_series(batch)
        batch_size = series.shape[0]
        instruction = self._instruction_embedding(self.caption_instruction, batch_size)
        caption_ids = torch.full(
            (batch_size, self.max_text_len),
            self.tokenizer.mask_token_id,
            device=self.device,
            dtype=torch.long,
        )
        clean_ids = torch.full_like(caption_ids, self.tokenizer.eos_token_id)
        condition = self._caption_condition(series, mask)

        for block_idx in range(self.num_blocks):
            attention, positions = self._caption_layout(instruction, condition, block_idx)
            start = block_idx * self.block_size
            block = slice(start, start + self.block_size)
            logits_start = positions.start + start
            clean_caption = self._embed_tokens(clean_ids)
            for step in range(self.block_steps - 1, -1, -1):
                noisy_caption = self._embed_tokens(caption_ids)
                logits = self._caption_logits(
                    instruction, condition, clean_caption, noisy_caption, attention
                )
                caption_ids[:, block] = self.dlm_sampler.reverse_block(
                    caption_ids[:, block],
                    logits[:, logits_start : logits_start + self.block_size],
                    step,
                    self.tokenizer.mask_token_id,
                )
                del logits
            clean_ids[:, block] = caption_ids[:, block]

        return caption_ids
