English | [中文](README.zh.md)

# Latent diffusion for hot-dog images

A small latent diffusion model that generates photographs of hot dogs. The generator is an ε-predicting DDPM trained on the latent codes of a frozen Stable Diffusion 2 autoencoder. It was the submitted model for an Imperial generative-modelling coursework.

![Sixteen samples from the submitted model](figures/ddpm_b336_down_samples.png)

## Result

The course scorer draws 1,024 images at 112×112 and reports a classifier score, a distributional score (CMMD), and a weight-size factor. These weights were scored twice:

| draw | mean P(hot dog) | CMMD | mark |
|---|---:|---:|---:|
| `25183e68` | 0.5230 | 0.749 | **22.8 / 25** |
| `40c3e03` | 0.5197 | — | 22.6 / 25 |

22.6 and 22.8 are two observed draws of the same weights. They are not a confidence interval. The full write-up is `MODEL_CARD.md`.

## Model

Training images are resized to 336×336 and encoded to a 4×42×42 latent. The UNet has width 112 and one stride-2 stage, so the middle blocks see a 21×21 map and a skip brings the full-resolution features back. It has 6,461,044 parameters, is stored in float16, and is cast back to float32 to sample. Sampling is the ancestral DDPM sampler for 1,000 steps. The decode is 336×336 and is then resized to 112×112.

The comparison that led here was approximately parameter-matched, not a single-factor ablation. A flat network of width 128 (6.26M parameters) at the same resolution scored 20.7/25: the classifier rose and CMMD got worse. Adding the coarse scale, and narrowing the width to 112 so the file stayed a similar size, moved both of those metrics the useful way. Earlier rectified-flow runs stayed near 16/25. The design notes and the negative results are in `MODEL_CARD.md`.

A separate from-scratch β-VAE, trained on MNIST and then on hot dogs, is described in `MODEL_CARD_VAE.md`. Its hot-dog samples are soft, which is the expected behaviour of squared-error reconstruction at 28×28.

## Run

PyTorch, torchvision, and CUDA are assumed to be installed. Other dependencies are in `requirements.txt`.

```bash
pip install -r requirements.txt
python generate.py --out samples --n 16
python selfeval.py samples
```

`generate.py` loads `checkpoints/b336_ddpm_down_60k/ema.pt` and writes `hotdog_00000.png` onward, each a 112×112 RGB PNG. `selfeval.py` scores a folder with the public hot-dog classifier. The first load of the autoencoder needs the Stable Diffusion 2 VAE weights. If the safetensors file fails to load, `vae.py` retries without them.

## Layout

| path | what it is |
|---|---|
| `generate.py` | sampling entry point |
| `models.py`, `ddpm.py`, `train_ddpm.py` | UNet, ancestral sampler, training |
| `vae.py` | frozen SD-2 encode and decode |
| `checkpoints/b336_ddpm_down_60k/ema.pt` | submitted generator |
| `vae_skeleton.py`, `train_vae.py`, `vae.pt`, `vae_mnist.pt` | the from-scratch VAE |
| `MODEL_CARD.md`, `MODEL_CARD_VAE.md` | the two write-ups |
