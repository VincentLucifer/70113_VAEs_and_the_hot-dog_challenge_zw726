English | [简体中文](README.zh.md)

# Hot-dog generator

**Coursework grade 97/100** · **Best Hot-dog Challenge score [23.2/25](reports/zw726-13b9c3be-preview.pdf)** (`13b9c3be`)

COMP 70113 coursework. The specification is `GenAI_Coursework.pdf`. Part 3 runs:

```bash
python generate.py --out DIR --n 1024
```

That command loads `checkpoints/b336_ddpm_down_60k/ema.pt` and writes `hotdog_00000.png` onward. Each file is a 112×112 RGB PNG. The default batch is 64. Do not train inside `generate.py`.

The generator is an ε-predicting DDPM on a frozen Stable Diffusion 2 VAE. Images are encoded at 336×336, so the latent is 4×42×42. The UNet has base width 112 and one stride-2 stage, 6,461,044 parameters, stored as float16 and cast to float32 on load. Sampling takes T=1000 ancestral steps, decodes to 336, and resizes to 112. Earlier submissions scored 23.0/25 on `32d03489`, 22.8/25 on `25183e68` and 22.6/25 on `40c3e03`. [MODEL_CARD.md](MODEL_CARD.md) is the account of that model. [MODEL_CARD_VAE.md](MODEL_CARD_VAE.md) is the separate from-scratch VAE for Part 1.

## Weights in this repository

| file | role |
|---|---|
| `checkpoints/b336_ddpm_down_60k/ema.pt` | the generator `generate.py` loads by default |
| `vae.pt` | Part 1 hot-dog VAE |
| `vae_mnist.pt` | Part 1 MNIST VAE |

`vae.pt` and `vae_mnist.pt` are restored here for completeness. The historical 23.0/25 submission omitted both files to reduce the weights counted by the efficiency score. That result applies to the historical submission, not this restored archive. The default DDPM generator does not load the Part 1 weights; select them explicitly with `--ckpt vae.pt` or `--ckpt vae_mnist.pt`.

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
