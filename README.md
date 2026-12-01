# Deepfake-Noises (`NoiseKL`)

Cross-generator deepfake detection via **NoiseKL** (residual noise encoding + diagonal Gaussian KL-divergence against learnable organic/AI source distributions), benchmarked 1:1 inside the [GenD](https://arxiv.org/abs/2508.06248) training and evaluation framework.

## 1. Setup

```bash
pip install -r requirements.txt
```

## 2. Datasets & Config Generation

Download any of the datasets below into `datasets/TwinD/` and `datasets/ZeroShot/<DatasetName>/{real,fake}/<video>/<frame>`, then generate the `.txt` split lists under `config/datasets/`:

```bash
python prepare_configs.py --seed 42
```

### Dataset Sources

| Split / Role | Dataset | Source Link (Download / Mirror) | Original Paper / Repo | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Train / Val** | **TwinD (FF++ & CCv2)** | [`yermandy/TwinD` (Hugging Face)](https://huggingface.co/datasets/yermandy/TwinD) | [FaceForensics++](https://github.com/ondyari/FaceForensics) / [GenD](https://arxiv.org/abs/2508.06248) | Contains 720 FF++ train videos (8 frames/video, `real`, `DF`, `F2F`, `FS`, `NT`, plus diffusion twins). Split 90/10 video-disjoint (`seed=42`). *Note: `yermandy/GenD` on HF was removed (`404`) due to EULA.* |
| **Zero-Shot Test** | **Celeb-DF v2** | [`thenewsupercell/celeb-df-image-dataset` (Hugging Face)](https://huggingface.co/datasets/thenewsupercell/celeb-df-image-dataset) | [Celeb-DF (arXiv:1909.12962)](https://arxiv.org/abs/1909.12962) | 10,165 test crops (`0=fake`, `1=real`). |
| **Zero-Shot Test** | **DFDC** | [`oussema3002/dfdc-faces-mtcnn` (Hugging Face)](https://huggingface.co/datasets/oussema3002/dfdc-faces-mtcnn) | [DFDC (Meta AI)](https://ai.meta.com/datasets/dfdc/) | 359 MTCNN face crops across 72 videos. |
| **Zero-Shot Test** | **WildDeepfake** | [`xingjunm/WildDeepfake` (Hugging Face)](https://huggingface.co/datasets/xingjunm/WildDeepfake) | [WildDeepfake (ACM MM)](https://huggingface.co/datasets/xingjunm/WildDeepfake) | 11,585 test frames across 60 videos (first 5 `real_test` + 5 `fake_test` shards). |

### Other Datasets Referenced by GenD (Gated / Manual Download)
The original GenD evaluation suite ([`src/utils/files.py`](src/utils/files.py)) also supports these benchmarks (most require accepting EULAs / access forms):
- **FaceForensics++ (full 32f)** — [GitHub](https://github.com/ondyari/FaceForensics) / [arXiv:1901.08971](https://arxiv.org/abs/1901.08971)
- **Celeb-DF v3** — [arXiv:2507.18015v1](https://arxiv.org/abs/2507.18015v1)
- **FaceShifter (FSh)** — [GitHub](https://github.com/maum-ai/faceshifter)
- **UADFV** — [arXiv:1806.02877](https://arxiv.org/abs/1806.02877)
- **DFDM** — [arXiv:2202.12951](https://arxiv.org/abs/2202.12951)
- **FFIW** — [arXiv:2103.16076](https://arxiv.org/abs/2103.16076)
- **DeepSpeak v1.1 / v2.0** — [arXiv:2408.05366](https://arxiv.org/abs/2408.05366)
- **KoDF** — [arXiv:2103.10094](https://arxiv.org/abs/2103.10094)
- **FakeAVCeleb** — [arXiv:2108.05080](https://arxiv.org/abs/2108.05080)
- **PolyGlotFake** — [arXiv:2405.08838](https://arxiv.org/abs/2405.08838)
- **IDForge v1** — [arXiv:2401.11764](https://arxiv.org/abs/2401.11764)
- **DF40** — [arXiv:2406.13495](https://arxiv.org/abs/2406.13495)

## 3. Running Aligned Experiments

All three experiments share the exact same `DINOv2_ViT_B` (`facebook/dinov2-base`, `layernorm` unfrozen) backbone, `TwinD` FF++ train/val splits, `ZeroShot` test splits, `AdamW` (`lr=3e-4`, `min_lr=1e-6`), `cyclic` LR scheduler (`num_epochs_in_cycle=10`), `batch_size=512` (`mini_batch_size=32`), `Augmentations()`, and `seed=0` (configured in [`src/exp/examples.py`](src/exp/examples.py)):

```bash
MPLBACKEND=Agg python run_exp.py gend-zeroshot-baseline
MPLBACKEND=Agg python run_exp.py noise-kl-zeroshot-unpaired
MPLBACKEND=Agg python run_exp.py noise-kl-zeroshot
```

## 4. Zero-Shot Results (`DINOv2_ViT_B`, `auroc_video` / `auroc_frame`)

| Model | FF++ Val (V) | CelebDF (V / F) | DFDC (V / F) | WildDeepfake (V / F) | 3-Dataset Mean (V / F) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `GenD` (unpaired) | `0.6658` | `0.6637` / `0.5710` | `0.5981` / `0.5750` | **`0.8033`** / `0.7147` | `0.6884` / `0.6202` |
| `NoiseKL` (unpaired) | **`0.8944`** | **`0.8283`** / **`0.7266`** | `0.6363` / `0.6186` | `0.5974` / `0.6939` | `0.6873` / `0.6797` |
| `NoiseKL` (paired, ep19 ckpt) | `0.8900` | `0.7844` / `0.7172` | **`0.6762`** / **`0.6476`** | `0.6827` / **`0.7391`** | **`0.7144`** / **`0.7013`** |
