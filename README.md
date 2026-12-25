English | [简体中文](README.zh.md)

# Hot-dog generator

**Coursework grade 97/100** · **Best Hot-dog Challenge score [23.2/25](reports/zw726-13b9c3be-preview.pdf)** (`13b9c3be`)

COMP 70113 coursework. The specification is `GenAI_Coursework.pdf`. Part 3 runs:

```bash
python generate.py --out DIR --n 1024
```

That command loads `checkpoints/b336_ddpm_down_60k/ema.pt` and writes `hotdog_00000.png` onward. Each file is a 112×112 RGB PNG. The default batch is 64. Do not train inside `generate.py`.

The generator is an ε-predicting DDPM on a frozen Stable Diffusion 2 VAE. Images are encoded at 336×336, so the latent is 4×42×42. The UNet has base width 112 and one stride-2 stage, 6,461,044 parameters, stored as float16 and cast to float32 on load. Sampling takes T=1000 ancestral steps, decodes to 336, and resizes to 112.

## Results

The course evaluation scores 1,024 generated 112×112 images using classifier confidence, diversity, distributional distance (CMMD) and the size of committed weights.

| Commit | Mean P(hot dog) ↑ | CMMD ↓ | Weights ↓ | Score ↑ |
|---|---:|---:|---:|---:|
| `13b9c3be` | 0.5126 | 0.751 | 12.3 MB | **23.2 / 25** |
| `32d03489` | 0.5172 | 0.764 | 12.3 MB | 23.0 / 25 |
| `25183e68` | 0.5230 | 0.749 | 17.1 MB | 22.8 / 25 |
| `40c3e03` | 0.5197 | — | 17.1 MB | 22.6 / 25 |

The final submission `13b9c3be` scored **23.2/25**. CMMD improved from 0.7636 on `32d03489` to 0.7507 at the same weight size of 12.3 MB. See the [generator model card](MODEL_CARD.md) and the [Part 1 VAE model card](MODEL_CARD_VAE.md).

## Weights in this repository

| file | role |
|---|---|
| `checkpoints/b336_ddpm_down_60k/ema.pt` | the generator `generate.py` loads by default |
| `vae.pt` | Part 1 hot-dog VAE |
| `vae_mnist.pt` | Part 1 MNIST VAE |

The final submission included only the DDPM EMA weights (12.3 MB). Earlier submission `25183e68` also included `vae.pt` and `vae_mnist.pt` (17.1 MB total). This archive restores both Part 1 files for completeness and has not been rescored. The default generator ignores them. Select either explicitly with `--ckpt vae.pt` or `--ckpt vae_mnist.pt`.

`figures/leaderboard.png` is the Part 1 leaderboard row for `580c25df`. That path is fixed by the specification.

## Layout

| file | role |
|---|---|
| `generate.py` | submission entry point |
| `models.py` | the UNet |
| `ddpm.py` | linear schedule and ancestral sampler |
| `train_ddpm.py` | DDPM training |
| `vae.py` | frozen SD-2 encode and decode |
| `vae_skeleton.py`, `train_vae.py` | Part 1 VAE |
| `train_flow_matching.py` | earlier rectified-flow runs, not the submitted generator |
| `selfeval.py` | local classifier check: `python selfeval.py DIR` |
| `courseutils.py` | dataset and public classifier |
| `requirements.txt` | packages beyond the provided PyTorch image |

A local check of a small batch is:

```bash
pip install -r requirements.txt
python generate.py --out samples --n 16
python selfeval.py samples
```

The base image already provides PyTorch, torchvision, and CUDA. The first VAE load needs the cached SD-2 weights. `safetensors` can fail to load that VAE; `vae.py` retries with `use_safetensors=False`.

## Reports

Final submission preview: [zw726-13b9c3be-preview.pdf](reports/zw726-13b9c3be-preview.pdf).
