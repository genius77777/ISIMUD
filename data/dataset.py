import json
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset


class CaptionDataset(Dataset):
    def __init__(self, folder, split, pad_length=128):
        folder = Path(folder)
        self.pad_length = pad_length
        self.values = np.load(folder / "all_ts.npy").astype(np.float32)
        windows = np.load(folder / f"{split}_ts_id.npy")
        captions = np.load(folder / f"{split}_captions.npy", allow_pickle=True)
        if self.values.ndim != 1 or windows.shape != (len(captions), 2):
            raise ValueError(
                f"{folder}: expected a 1D series and one [start, end) pair per caption"
            )
        metadata_path = folder / "metadata.json"
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        series = metadata.get("series") or [{"offset_open": [0, len(self.values)]}]
        self.prefixes = [self._caption_prefix(entry, metadata) for entry in series]

        starts, ends = np.asarray([entry["offset_open"] for entry in series], dtype=np.int64).T
        series_ids = np.searchsorted(starts, windows[:, 0], side="right") - 1
        valid = (series_ids >= 0) & (windows[:, 1] <= ends[series_ids])
        self.windows = windows[valid].astype(np.int64)
        self.indices = series_ids[valid]
        self.captions = captions[valid]
        if not len(self.windows):
            raise ValueError(f"{folder}: no valid {split} windows")

    @staticmethod
    def _caption_prefix(entry, metadata):
        description = entry.get("description", metadata.get("description", ""))
        info = entry.get("dataset_info", metadata.get("dataset_info", ""))
        prefix = f"This series belongs to {description}. " if description else ""
        return prefix + (f"{info} " if info else "")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        start, end = self.windows[index]
        length = int(end - start)
        if not 0 < length <= self.pad_length or start < 0 or end > len(self.values):
            raise ValueError(f"Invalid window [{start}, {end}) for pad_length={self.pad_length}")
        values = self.values[start:end]
        missing = np.isnan(values)
        observed = values[~missing]
        if len(observed):
            mean, std = float(observed.mean()), float(observed.std())
        else:
            mean, std = 0.0, 1.0
        if std < 1e-5:
            mean, std = 0.0, 1.0

        series = np.zeros(self.pad_length, dtype=np.float32)
        series[-length:] = np.where(missing, mean, values)
        mask = np.zeros_like(series)
        mask[-length:] = 1
        return {
            "hist_ts": series,
            "hist_pad_mask": mask,
            "hist_len": length,
            "hist_cap": self.prefixes[self.indices[index]] + str(self.captions[index]),
            "mean": np.array([mean]),
            "std": np.array([std]),
        }
