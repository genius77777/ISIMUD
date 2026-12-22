import torch
import torch.nn.functional as F


class MaskedDiffusionSampler:
    def forward_block(self, x0, t, mask_token_id, block_steps=8):
        batch_size, length = x0.shape
        probability = (t + 1) / block_steps
        probability = probability[:, None].repeat(1, length)
        masked = torch.rand((batch_size, length), device=x0.device) < probability
        return torch.where(masked, mask_token_id, x0).long(), probability

    def reverse_block(self, tokens, logits, step, mask_token_id):
        masked = tokens == mask_token_id
        counts = masked.sum(dim=1) // (step + 1)
        predicted = logits.argmax(dim=-1)
        confidence = F.softmax(logits, dim=-1).gather(-1, predicted.unsqueeze(-1)).squeeze(-1)
        confidence = confidence.masked_fill(~masked, -torch.inf)
        result = tokens.clone()
        for row, count in enumerate(counts.tolist()):
            if count:
                indices = confidence[row].topk(count).indices
                result[row, indices] = predicted[row, indices]
        return result
