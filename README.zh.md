[English](README.md) | 简体中文

# 热狗图像的潜变量扩散模型

**作业总分 97/100** · **热狗生成挑战最高分 [23.2/25](reports/zw726-13b9c3be-preview.pdf)** (`13b9c3be`)

一个生成热狗照片的小型潜变量扩散模型。生成器是 ε 预测的 DDPM，训练在冻结的 Stable Diffusion 2 自编码器的潜变量上。这是帝国理工一门生成模型课的提交模型。

![提交模型抽出的 16 张图](figures/ddpm_b336_down_samples.png)

## 结果

课程评分从 1024 张 112×112 的图计算分类器分数、分布分数（CMMD）和权重大小系数。下表列出最终提交和部分较早提交的成绩。

| 抽图 | 平均 P(热狗) | CMMD | 权重 | 分数 |
|---|---:|---:|---:|---:|
| `13b9c3be` | 0.5126 | 0.751 | 12.3 MB | **23.2 / 25** |
| `32d03489` | 0.5172 | 0.764 | 12.3 MB | 23.0 / 25 |
| `25183e68` | 0.5230 | 0.749 | 17.1 MB | 22.8 / 25 |
| `40c3e03` | 0.5197 | — | 17.1 MB | 22.6 / 25 |

23.0 和 22.8 是同一份生成器。22.8 那次还带着两个 Part 1 的 VAE 文件。GitHub 当前版本已恢复 `vae.pt`（热狗 VAE）和 `vae_mnist.pt`（MNIST VAE），方便保留完整作业；23.0/25 是当时移除这两个文件后的历史提交成绩，不代表恢复权重后的版本已重新评分。完整说明在 [MODEL_CARD.md](MODEL_CARD.md)。

## 模型

训练图缩放到 336×336，编码成 4×42×42 的潜变量。UNet 宽度为 112，有一层步长为 2 的下采样，中间层看 21×21 的特征图，再通过跳连把全分辨率特征接回来。参数量 6,461,044，以 float16 保存，采样前转回 float32。采样是 1000 步的 ancestral DDPM。解码得到 336×336，再缩放到 112×112。

选这个结构时做的是近似参数量匹配，不是严格的单变量消融。同样分辨率下，宽度 128 的平坦网络（626 万参数）得分 20.7/25：分类器上升，CMMD 变差。加上这一层粗尺度，并把宽度收到 112 以维持相近的文件大小之后，两项指标一起变好。更早的 rectified flow 停在大约 16/25。设计理由和负面结果写在 [MODEL_CARD.md](MODEL_CARD.md)。

另一部分是从零训练的 β-VAE，先在 MNIST 上、再在热狗上，说明见 [MODEL_CARD_VAE.md](MODEL_CARD_VAE.md)。热狗样本是糊的，这是 28×28 上平方误差重建的预期表现。

## 运行

假定已经安装 PyTorch、torchvision 和 CUDA。其余依赖在 `requirements.txt`。

```bash
pip install -r requirements.txt
python generate.py --out samples --n 16
python selfeval.py samples
```

`generate.py` 默认加载 `checkpoints/b336_ddpm_down_60k/ema.pt`；如需使用 Part 1 VAE，可加上 `--ckpt vae.pt` 或 `--ckpt vae_mnist.pt`。默认命令写出 `hotdog_00000.png` 起的 112×112 RGB PNG。`selfeval.py` 用公开的热狗分类器给一个文件夹打分。第一次加载自编码器需要 Stable Diffusion 2 的 VAE 权重。如果 safetensors 加载失败，`vae.py` 会改用不带 safetensors 的方式再试一次。

## 文件

| 路径 | 内容 |
|---|---|
| `generate.py` | 采样入口 |
| `models.py`、`ddpm.py`、`train_ddpm.py` | UNet、ancestral 采样、训练 |
| `vae.py` | 冻结的 SD-2 编码和解码 |
| `checkpoints/b336_ddpm_down_60k/ema.pt` | 提交的生成器 |
| `vae_skeleton.py`、`train_vae.py` | 从零训练的 VAE |
| `vae.pt`、`vae_mnist.pt` | Part 1 热狗和 MNIST VAE 权重 |
| [MODEL_CARD.md](MODEL_CARD.md)、[MODEL_CARD_VAE.md](MODEL_CARD_VAE.md) | 两份说明 |

## 报告

最终提交预览报告：[zw726-13b9c3be-preview.pdf](reports/zw726-13b9c3be-preview.pdf)。
