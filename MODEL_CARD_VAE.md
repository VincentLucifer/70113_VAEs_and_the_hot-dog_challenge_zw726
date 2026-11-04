# Model card: Part 1, your own VAE

A convolutional beta-VAE, trained from scratch, first on MNIST and then
on hot dogs. No pretrained weights. Parameter counts below are
`sum(p.numel() for p in model.parameters())`.

## Architecture and parameter count

Encoder: three convolutions (28->14->7, then a 3x3 at 7x7), BatchNorm,
LeakyReLU, then two linear heads for mu and log sigma^2.
Reparameterisation is z = mu + exp(0.5 * log sigma^2) * eps, with
eps ~ N(0, I). Decoder: a linear layer back to 7x7, then three
transposed convolutions (7x7, then 14x14, then 28x28), then sigmoid
(MNIST) or tanh (hot dogs). Channel width `base=32`.

| stage | input | latent | likelihood | parameters |
|---|---|---:|---|---:|
| MNIST | 28x28x1 | 32 | Bernoulli | **823,425** |
| hot dogs | 28x28x3 | 10 | Gaussian | **411,479** |

Both are under 1 million. The convolutional body is the same width.
The hot-dog count is lower because the three linear layers shrink with
the latent size (7x7x128 = 6272 units into the heads). Going from 1 to
3 channels only adds the first and last convolution.

## Likelihood choice, for each stage, and why

MNIST pixels sit on 0 and 1 (`figures/mnist_pixels.png`). A Bernoulli
likelihood matches that, so the data stay in [0, 1] and the decoder
ends in a sigmoid. The reconstruction term is binary cross-entropy,
summed over pixels and averaged over the batch.

Hot-dog pixels, after the resize, fill the range rather than sitting
on two values (`figures/hotdog_pixels.png`). A Gaussian likelihood is
the match. The decoder ends in tanh, and each training image is mapped
with `(x - 0.5) / 0.5`, into [-1, 1], so the target range and the
output activation agree.

The implemented term is not identical to the unit-variance Gaussian
negative log likelihood. For a fixed variance of 1,

-log N(x; mu, I) = (1/2) * ||x - mu||^2 + (D/2) * log(2 * pi).

`F.mse_loss(..., reduction="sum") / batch` in `vae_loss` is
||x - mu||^2, summed over pixels and averaged over the batch. The
additive constant is omitted, and so is the factor 1/2. The decoder
mean that minimises this term is the same as the mean that minimises
the NLL, because a positive scale and an additive constant do not move
it. The scale does change the balance against the KL. At beta = 1 the
squared-error term is twice the variable part of that NLL, so this
beta is not the textbook unit-variance weighting.

KL against N(0, I) is the usual closed form,
-0.5 * sum(1 + log sigma^2 - mu^2 - exp(log sigma^2)),
averaged over the batch. beta multiplies that term.

## Training, both stages

Same loop for both. Adam, learning rate 2 * 10^-3, batch 128,
60 epochs, seed 0. beta starts near 0 and reaches 1 at epoch 20
(`beta = min(1, (epoch+1) / 20)`), then stays at 1.
GPU: NVIDIA GeForce RTX 3050 Laptop (4 GB).

| stage | training loop | peak allocated | final reconstruction | final KL |
|---|---:|---:|---:|---:|
| MNIST | 4.3 min | 58 MB | 71.0 | 25.1 |
| hot dogs | 0.7 min | 74 MB | 351.6 | 23.4 |

The hot-dog loop is short because the images are cached in RAM at
28x28 after one decode of the JPEGs (9,000 train, 1,000 test). On
MNIST the total rises through the annealing window because beta, not
the reconstruction, is increasing; both terms then flatten
(`figures/mnist_curves.png`). On hot dogs both terms fall and then
level off, with the reconstruction still drifting down slightly at
epoch 60 (`figures/hotdog_curves.png`).

A KL of exactly zero, with every sample identical, would be the
collapsed solution in which q(z|x) has ignored x. The final KL is
25.1 on MNIST and 23.4 on hot dogs, so that extreme did not happen.
A non-zero KL is only one piece of evidence. It does not show that
every latent dimension is used. The reconstructions supply the other
piece that was actually looked at: they are not copies of one image,
and on hot dogs the plate and the rough position of the sausage still
follow the input (`figures/hotdog_recon.png`). Together those
observations make a single ignored code unlikely. They do not measure
how many of the 32 MNIST dimensions, or of the 10 hot-dog dimensions,
carry information. A per-dimension KL, and the variance of mu across
the test set, were not computed.

## Figures

MNIST loss curves. The top row of the reconstructions is the input.

![](figures/mnist_curves.png)

MNIST reconstructions.

![](figures/mnist_recon.png)

MNIST prior samples.

![](figures/mnist_samples.png)

MNIST interpolation.

![](figures/mnist_interp.png)

MNIST t-SNE.

![](figures/mnist_tsne.png)

Hot-dog loss curves.

![](figures/hotdog_curves.png)

Hot-dog reconstructions.

![](figures/hotdog_recon.png)

Hot-dog prior samples, with the interpolation underneath.
Prior samples are also saved alone as `figures/vae_samples.png`.

![](figures/hotdog_samples_interp.png)

## Leaderboard entry

Part 1 commit `580c25df081e`, scored 2026-10-20. Mean P(hot dog)
0.0054, diversity 0.9600, metric 0.0052, CMMD 6.614, challenge marks
**0.0 / 25**, position 74 of 74. That is the expected near-zero score
for the scratch VAE. The row is `figures/leaderboard.png`.

## Analysis

MNIST works because a conditional mean is still a digit. The pixels
are nearly binary and the modes are few. Prior samples are readable
digits (`figures/mnist_samples.png`).

The t-SNE figure is a 2-D embedding of 5,000 test-set latent means,
coloured by a label the model never sees (`figures/mnist_tsne.png`).
In this embedding, 0 and 1 form tighter groups than the other digits,
and 4 and 9 fall near each other. That is a property of this plot.
It is not a measurement that the encoder represents a shared stroke,
and another perplexity or seed could move those neighbours. One
interpolation, the latent means of a test 7 and a test 2
(`figures/mnist_interp.png`), stays a single shape rather than a
double exposure of the two inputs. The middle of that one path looks
like a looped digit. That is an observation of one pair, not a claim
that the latent space is organised as digit geometry.

The hot-dog sheets are consistent with averaging under squared-error
reconstruction. For a fixed code, summed squared error is reduced by
predicting a mean of the images compatible with that code, which
softens edges and toppings. Reconstructions still show a plate and
the rough position of a sausage (`figures/hotdog_recon.png`). Prior
samples are brown discs on pale rings, and the interpolation stays on
that soft shape (`figures/hotdog_samples_interp.png`). That is what a
conditional mean looks like. It was not separated from the other
choices that changed with the dataset: latent size 10 rather than 32,
the 28x28 resize, three input channels, and the tanh output. None of
those was ablated. The non-zero KL and the reconstructions that still
follow their own inputs are the evidence against a single ignored
code, as qualified above. They are not a proof that all ten
dimensions are active.

## External code

The hot-dog images and the public classifier come from
`icl_dl_cw2_utils`, reached through `courseutils.py`. That file is
the dataset interface. It does not contain the training loop. MNIST
is `torchvision.datasets.MNIST`. The loop that was run is
`train_vae.py`. It keeps the structure of the course starter that
originally lived in `vae_skeleton.py`: Adam, a beta ramp over the
first third of the epochs, and a loss that returns the reconstruction
and the KL separately. The two-stage 28x28 training, the Bernoulli
and Gaussian choices, and the figures were written for this
submission. The VAE weights are not pretrained.

## Generative AI Usage Declaration

I independently wrote the Part 1 VAE implementation and the main content of
this model card. Generative AI (Grok 4.7 via Cursor) was used to review the
code for potential bugs and logical inconsistencies, and to check and polish
the report for clarity, grammar, consistency, and coverage of the coursework
requirements.

All AI-generated suggestions were reviewed before being incorporated. I
conducted the model training and evaluated the experimental results myself.
I take full responsibility for the final code, results, analysis, and report.