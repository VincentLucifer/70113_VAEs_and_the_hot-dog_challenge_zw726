# Model card: Part 1, your own VAE

A convolutional β-VAE, trained from scratch, first on MNIST and then on hot dogs. No pretrained weights. Parameter counts below are `sum(p.numel() for p in model.parameters())`.

## Architecture and parameter count

Encoder: three convolutions (28→14→7, then a 3×3 at 7×7), BatchNorm, LeakyReLU, then two linear heads for μ and log σ². Reparameterisation is z = μ + exp(½ log σ²) ⊙ ε, ε ~ N(0, I). Decoder: linear layer back to 7×7, two transposed convolutions, then sigmoid (MNIST) or tanh (hot dogs). Channel width `base=32`.

| stage | input | latent | likelihood | parameters |
|---|---|---:|---|---:|
| MNIST | 28×28×1 | 32 | Bernoulli | **823,425** |
| hot dogs | 28×28×3 | 10 | Gaussian | **411,479** |

Both are under 1 million. The convolutional body is the same width. The hot-dog count is lower because the three linear layers shrink with the latent size (7×7×128 = 6272 units into the heads); going from 1 to 3 channels only adds the first and last convolution.

## Likelihood choice, for each stage, and why

MNIST pixels sit on 0 and 1 (`figures/mnist_pixels.png`). A Bernoulli likelihood matches that, so the data stay in [0, 1] and the decoder ends in a sigmoid. The reconstruction term is binary cross-entropy, summed over pixels and averaged over the batch.

Hot-dog pixels, after the resize, fill the range rather than sitting on two values (`figures/hotdog_pixels.png`). A Gaussian likelihood is the match, and its negative log likelihood (up to a constant) is squared error. The decoder ends in tanh, and each training image is mapped with `(x - 0.5) / 0.5`, i.e. into [-1, 1], so the target range and the output activation agree.

KL against N(0, I) is the usual closed form, -½ Σ (1 + log σ² - μ² - exp(log σ²)), averaged over the batch. β multiplies that term.

## Training, both stages

Same loop for both. Adam, learning rate 2×10⁻³, batch 128, 60 epochs, seed 0. β starts near 0 and reaches 1 at epoch 20 (`β = min(1, (epoch+1) / 20)`), then stays at 1. GPU: NVIDIA GeForce RTX 3050 Laptop (4 GB).

| stage | training loop | peak allocated | final reconstruction | final KL |
|---|---:|---:|---:|---:|
| MNIST | 4.3 min | 58 MB | 71.0 | 25.1 |
| hot dogs | 0.7 min | 74 MB | 351.6 | 23.4 |

The hot-dog loop is short because the images are cached in RAM at 28×28 after one decode of the JPEGs (9,000 train, 1,000 test). KL does not go to zero on either run, so this is not posterior collapse. On MNIST the total rises through the annealing window because β, not the reconstruction, is increasing; both terms then flatten (`figures/mnist_curves.png`). On hot dogs both terms fall and then level off, with the reconstruction still drifting down slightly at epoch 60 (`figures/hotdog_curves.png`).

## Figures

MNIST, top row of reconstructions is the input:

![MNIST pixels](figures/mnist_pixels.png)
![MNIST curves](figures/mnist_curves.png)
![MNIST reconstructions](figures/mnist_recon.png)
![MNIST prior samples](figures/mnist_samples.png)
![MNIST interpolation](figures/mnist_interp.png)
![MNIST t-SNE](figures/mnist_tsne.png)

Hot dogs, same layout. Prior samples are also saved as `figures/vae_samples.png`.

![Hot-dog pixels](figures/hotdog_pixels.png)
![Hot-dog curves](figures/hotdog_curves.png)
![Hot-dog reconstructions](figures/hotdog_recon.png)
![Hot-dog prior samples](figures/hotdog_samples.png)
![Hot-dog interpolation](figures/hotdog_interp.png)

## Leaderboard entry

Part 1 commit `580c25df081e`, scored 2026-10-20. Mean P(hot dog) 0.0054, diversity 0.9600, metric 0.0052, CMMD 6.614, challenge marks **0.0 / 25**, position 74 of 74. That is the expected near-zero score for the scratch VAE.

![Part 1 leaderboard row](figures/leaderboard.png)

## Analysis

MNIST works because a conditional mean is still a digit. The pixels are nearly binary, the modes are few, and the t-SNE of test-set latent means (5,000 points, coloured by the label the model never saw) separates the ten classes. 0 and 1 are compact and isolated. 4 and 9 land next to each other: they share a vertical stroke and an open bowl, so the encoder has less to distinguish them by. Prior samples are readable digits. Interpolating the means of a test 7 and a test 2 does not ghost the two images on top of each other; it passes through a single intermediate shape, close to an 8.

The same objective fails on hot dogs for a property of the loss, not because the network failed to train. Squared error is minimised by the mean of every image consistent with z. Reconstruction still shows the plate and the rough position of the sausage, because z sampled from q(z|x) picks out which training image is meant, but edges and toppings are averaged away. A z drawn from the prior sits between those modes. The mean of many hot dogs is a brown disc on a pale ring, which is what the prior sheet is. The interpolation stays on that blob: both endpoints are already conditional averages, so the path has no sharp image to travel through. KL staying near 23, and the eight reconstructions not being copies of one another, is the check that the decoder has not ignored z.

## External code

The dataset loader and the starter training loop are the coursework utilities (`icl_dl_cw2_utils`, `courseutils.py`). MNIST is `torchvision.datasets.MNIST`. The VAE itself is not pretrained. The implementation was drafted with an AI coding assistant and then trained and checked locally.
