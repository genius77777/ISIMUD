# ISIMUD: A Unified Diffusion Model for Time Series Captioning and Generation

[Paper](https://openreview.net/forum?id=t6AXbabKFG)

## Installation

### 1. Environment

Use Linux, Python 3.11, the CUDA 12 toolkit, and GPUs with BF16 support.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install "flash-attn>=2.7,<3" --no-build-isolation
```

### 2. Datasets

Download [BOOK-OF-ISIMUD](https://drive.google.com/file/d/1dFB-0JZyI9_QVlyCyzWuG_LaMfPBw9-c/view?usp=sharing) and extract the archive. Place the dataset folders directly under `./datasets/`. If using a subset, list only the available folders in `configs/train.yaml` and `configs/evaluate.yaml`.

```text
datasets/
├── ercot/
│   ├── all_ts.npy
│   ├── metadata.json
│   ├── train_ts_id.npy
│   ├── train_captions.npy
│   ├── test_ts_id.npy
│   └── test_captions.npy
├── favorita_transactions/
└── ...
```

### 3. Pretrained models

The default configuration loads [SDAR](https://huggingface.co/JetLM/SDAR-1.7B-Chat) from Hugging Face. For a local copy, download the full model repository and set `backbone` in `configs/model.yaml`:

```yaml
backbone: /path/to/SDAR
```

### 4. CTTP and J-FTSD

Download [LongCLIP](https://huggingface.co/zer0int/LongCLIP-GmP-ViT-L-14) to `./save/LongCLIP/`.

Download the [CTTP evaluator](https://drive.google.com/file/d/1oHk3wVGCnYPHELplvt2QNDffiog5r1dc/view?usp=sharing) and extract the `CTTP/` folder into the repository root.

```text
CTTP/
├── model_configs.yaml
├── clip_model_best.pth
├── jftsd_mean.npy
└── jftsd_cov.npy
```

## Training and evaluation

### 1. Train

```bash
bash scripts/train.sh --output save
```

The last completed epoch is saved to `save/checkpoint_last.pth`.

### 2. Evaluate a checkpoint

```bash
bash scripts/evaluate.sh --checkpoint save/checkpoint_last.pth --output save/eval --cttp ./CTTP
```

## Citation

If you use ISIMUD in your research, please cite our paper:

```bibtex
@inproceedings{gu2027isimud,
  title     = {{ISIMUD}: A Unified Diffusion Model for Time Series Captioning and Generation},
  author    = {Gu, Shuqi and Zhao, Yongxiang and Feng, Kun and Fang, Yuchen and Lu, Xingyu and Ma, Lintao and Ren, Kan},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=t6AXbabKFG}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
