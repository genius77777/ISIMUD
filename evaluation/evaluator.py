import csv
import json

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader, Subset

from data import CaptionDataset

from .metrics import calculate_frechet_distance, rouge_l


class CTTP:
    def __init__(self, folder, device):
        from .cttp import CLIPModel_PatchTST

        config = yaml.safe_load((folder / "model_configs.yaml").read_text())
        config["device"] = device
        self.model = CLIPModel_PatchTST(config)
        self.model.load_state_dict(
            torch.load(folder / "clip_model_best.pth", map_location="cpu", weights_only=True)
        )
        self.model.to(device).eval()
        self.mean = np.load(folder / "jftsd_mean.npy")
        self.cov = np.load(folder / "jftsd_cov.npy")

    def score(self, batch, series, captions):
        mask = batch["hist_pad_mask"].to(series.device)
        reference_series = self.model.get_ts_coemb(batch["hist_ts"].to(series.device), mask)
        reference_text = self.model.get_text_coemb(batch["hist_cap"])
        generation = (self.model.get_ts_coemb(series, mask) * reference_text).sum()
        captioning = (reference_series * self.model.get_text_coemb(captions)).sum()
        joint = torch.cat([self.model.get_ts_coemb(series), reference_text], dim=1).double()
        return generation, captioning, joint


def score_dataset(model, loader, output, cttp):
    totals = torch.zeros(4, device=model.device, dtype=torch.float64)
    if cttp:
        feature_dim = len(cttp.mean)
        feature_sum = torch.zeros(feature_dim, device=model.device, dtype=torch.float64)
        outer_sum = feature_sum.new_zeros((feature_dim, feature_dim))

    with output.open("w") as stream:
        for batch in loader:
            captions = model.tokenizer.batch_decode(
                model.generate_caption(batch), skip_special_tokens=True
            )
            series = model.generate_series(batch)
            totals[0] += len(captions)
            totals[1] += sum(rouge_l(pred, ref) for pred, ref in zip(captions, batch["hist_cap"]))
            if cttp:
                generation, captioning, joint = cttp.score(batch, series, captions)
                totals[2] += generation
                totals[3] += captioning
                feature_sum += joint.sum(0)
                outer_sum += joint.T @ joint
            for caption, values, length in zip(
                captions, series.tolist(), batch["hist_len"].tolist()
            ):
                print(json.dumps({"caption": caption, "series": values[-length:]}), file=stream)

    if dist.is_initialized():
        dist.all_reduce(totals)
        if cttp:
            dist.all_reduce(feature_sum)
            dist.all_reduce(outer_sum)

    count, rouge, generation, captioning = totals.tolist()
    scores = {"rougeL": rouge / count}
    if cttp:
        if count < 2:
            raise ValueError("J-FTSD requires at least two examples")
        mean = feature_sum / count
        cov = (outer_sum - feature_sum[:, None] * mean) / (count - 1)
        scores.update(
            generation_cttp=generation / count,
            captioning_cttp=captioning / count,
            jftsd=calculate_frechet_distance(
                cttp.mean, cttp.cov, mean.cpu().numpy(), cov.cpu().numpy()
            ),
        )
    return scores


def _rank_subset(dataset, rank, world_size):
    size, extra = divmod(len(dataset), world_size)
    start = rank * size + min(rank, extra)
    stop = start + size + (rank < extra)
    return Subset(dataset, range(start, stop))


@torch.no_grad()
def evaluate(model, config, args, rank, world_size, seed_all):
    cttp = CTTP(args.cttp, model.device) if args.cttp else None
    rows = []
    for name in config["datasets"]:
        dataset = CaptionDataset(args.data / name, "test", args.pad_length)
        subset = _rank_subset(dataset, rank, world_size)
        loader = DataLoader(subset, batch_size=config["batch_size"])
        runs = []
        for seed in config["seeds"]:
            seed_all(seed)
            output = args.output / f"{name}.{seed}.{rank}.jsonl"
            scores = score_dataset(model, loader, output, cttp)
            runs.append(scores)
            rows.append(dict(dataset=name, seed=seed, **scores))
            if rank == 0:
                print(name, seed, scores, flush=True)

        for label, aggregate in [("mean", np.mean), ("std", np.std)]:
            summary = {key: aggregate([run[key] for run in runs]) for key in runs[0]}
            rows.append(dict(dataset=name, seed=label, **summary))
        if rank == 0:
            with (args.output / "results.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
