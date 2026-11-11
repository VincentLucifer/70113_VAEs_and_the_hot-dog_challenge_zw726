# Model card: hot-dog generator

The generator scored by `python generate.py` is `checkpoints/b336_ddpm_down_60k/ema.pt`. It is an
eps-predicting DDPM in the latent space of a frozen Stable Diffusion 2 VAE. Training images are
336x336, so the latent is 4x42x42. The UNet has base width 112 and one stride-2 stage: the middle
blocks run on a 21x21 map, and a skip brings the full-resolution features back. It has 6,461,044
parameters and no attention. Sampling is the ancestral DDPM sampler for T=1000, a decode to 336x336,
and a bilinear resize to the required 112x112.

These weights were scored on `40c3e03` at 22.6/25, mean P(hot dog) 0.5197, and on `25183e68` at
**22.8/25**. The second row, 20:03:25 UTC on 30 October 2026, rank 5 of 122, is the one copied in
full below. The preview's "23/25" is rounded. Later commits resubmit this same EMA and edit the
card. They do not change the network, the sampler, or the weight file. Through `cba5f2f`, the
recorded Part 3 marks on that file are 22.5, 22.6, and 22.8. A later card-only submission of the
same file scored 22.7/25. Its classifier mean and CMMD are not in the stored previews, so they are
not copied here. These marks are separate draws of 1,024 images. They are not a statistical
interval, and they do not predict where another draw will land. The flat 336 network that scored
20.7 on `9a27fb6b` is a different file and is not loaded by `generate.py`.

`25183e68` reported mean P(hot dog) **0.5230**, diversity 1, classifier score **100.0**, CMMD
**0.7490**, distributional score **91.6**, geometric mean **95.70**, weights **17.1 MB**, efficiency
**68.9**, 140 seconds, and a final score of **91.23**, which is 22.8/25. For this submission, the
official scorer maps a mean P(hot dog) of 0.5230 to the maximum classifier score of 100.0. The
dataset reference anchor is 0.4656, which maps to 90; merely exceeding that anchor does not
necessarily imply saturation. That is an average probability, not a count of clean images. CMMD
0.7490 is past the staff reference of 0.76, so the distributional score is 91.6 rather than 90. The
newest stored row for this EMA is `cba5f2f`, scored 09:39 UTC on 3 November 2026: mean P(hot dog)
0.5274, diversity 1, classifier score 100.0, CMMD 0.7773, distributional score 89.8, geometric mean
94.76, the same 17.1 MB and efficiency 68.9, 183 seconds, final 90.33, rank 11 of 178, and
**22.6/25**. The preview's "23/25" is rounded. Those 17.1 MB totals included `vae.pt` and
`vae_mnist.pt`. This commit drops both and keeps the same EMA. Committed weights fall from 17.1 MB
to 12.3 MB, efficiency rises from 68.9 to 80.1, and `32d03489` scores **23.0/25** (P 0.5172, CMMD
0.7636).

## Design decisions

Three choices determine the submitted model: DDPM rather than rectified flow, a 336 encoding rather
than 224, and one coarse scale at a width chosen to keep the parameter count near the flat 336
network. Each subsection separates the reason the run was started from what was measured and from
what that measurement supports.

### Why DDPM

**Hypothesis.** An eps-predicting DDPM with a fixed linear beta schedule is a standard latent
generator, and the course UNet can implement it without a new architecture.

**Observation.** The best rectified-flow submission in this line, `daae1c0`, scored 15.9/25. The
flat 112 eps-DDPM, `5e6fe7c`, scored 16.9/25 with mean P(hot dog) 0.2375 and CMMD 1.918. The same
112 network with v-prediction, `6a817b1`, scored 16.5/25 and was worse on both metrics.

**Interpretation.** Leaving flow for eps-prediction is supported by that gap. v-prediction was not
retried at a larger resolution. The gap from 15.9 to 16.9 is larger than the 0.2-mark gap between
later repeated rolls of one weight file, but the two methods also differ in sampler and objective,
so the comparison is between procedures, not between two copies of one network.

### Why 336

**Hypothesis.** Encoding a larger image gives the generator a finer latent before the required
resize back to 112. On the public classifier, real images reconstructed by the frozen VAE and
resized to 112 scored 0.233 at 112, 0.380 at 224, 0.501 at 336, 0.483 at 448, and 0.538 at 512.
These 64-image checks provide exploratory evidence for choosing the resolution, but are too small to
establish a statistically reliable ranking. They are also not official CMMD measurements.

**Observation.** The best roll of the 224 eps-DDPM is `01a9adc` at 19.9/25, mean P(hot dog) 0.3521,
CMMD 0.798. The best roll of the flat 336 eps-DDPM, base 128 and no downsampling, is `9a27fb6b` at
20.7/25, mean P(hot dog) 0.4328, CMMD 1.0236. The classifier term rose and the CMMD term worsened.
Other rolls of that same flat file sit between 20.4 and 20.7.

**Interpretation.** A higher resolution moved the two challenge terms in opposite directions. The
geometric mean is why the mark only went from 19.9 to 20.7: a gain on one side is worth about half
when the other side falls. CMMD of the reconstructions was never measured, because this repository
has no CMMD implementation, so the 224-to-336 CMMD change is not split here into encoder error and
generator error. A 512 encoding of the flat network was trained and then not adopted. Its local
64-image means stayed near 0.30, and the official run recorded no score. That attempt is under
failure modes.

### Why one coarse scale

**Hypothesis.** Counting every 3x3 along the longest path of the flat UNet gives a theoretical
receptive field of 23 latent pixels: the input convolution, then two convolutions in each of d1, d2,
mid, u1 and u2. On a 42x42 grid that support covers about half of the latent. This is an upper bound
on which pixels can affect an output, not the effective field the network uses, and it does not show
that a flat layer cannot relate the bun to the sausage. The design motive for one stride-2 stage is
narrower than that: put the middle blocks on a 21x21 map, so each of those pixels is a function of a
wider patch, and keep a skip from the full-resolution block. The width was cut from 128 to 112 at
the same time, so that the parameter count would stay near 6,256,772. Measured sizes with
`down=True` were 4,814,948 at base 96, 5,607,084 at 104, 6,461,044 at 112, 7,376,828 at 120, and
8,354,436 at 128. Base 112 was the closest, at 6,461,044. The comparison is an approximately
parameter-matched architectural comparison. It is not a single-variable ablation.

**Observation.** Eps-prediction, the linear schedule, the effective batch of 256, the 60,000 steps,
and the 336 latent cache were held fixed. The network was trained from scratch, not fine-tuned from
the flat EMA. Official mean P(hot dog) moved from 0.4328 to 0.5230, and CMMD from 1.0236 to 0.7490,
taking the mark from 20.7 to 22.8. A second roll of the new file scored 22.6. Locally, one seed of
64 images, resized to 112, gave:

| step | flat loss | flat P | down loss | down P |
|---:|---:|---:|---:|---:|
| 9,999 | 0.134 | 0.315 | - | - |
| 19,999 | 0.127 | 0.344 | 0.1287 | 0.4549 |
| 29,999 | 0.127 | 0.387 | 0.1289 | 0.4739 |
| 39,999 | 0.127 | 0.402 | 0.1265 | 0.5124 |
| 49,999 | 0.125 | 0.407 | 0.1261 | 0.5219 |
| 59,999 | 0.125 | 0.417 | 0.1261 | 0.5248 |

The stride-2 log retained from step 19,999, so the 10,000-step point is absent rather than zero.
Each cell is one draw. A difference of about 0.01 on 64 images is inside the noise of that draw and
is not read as a stable gain. The rise from 0.4549 to 0.5248 across the second half of the stride-2
run, and the gap at step 59,999 between 0.417 and 0.5248, are much larger than that. The submitted
file is step 59,999. The official 1,024-image mean was 0.5230, which is consistent with the local
0.5248. Agreement of those two means does not show that the 64-image draw was not an outlier, and it
does not turn the earlier local points into a confidence interval.

**Interpretation.** Both official metrics moved in the useful direction, by more than the gap
between the repeated rolls already recorded for either file, with the encoder and the cache held
fixed. That is consistent with the coarse scale helping. It does not isolate the stride-2 stage from
the width change, from a different initialisation, or from training noise. The final noise-loss EMAs
are close, 0.125 on the flat run and 0.126 on this one, under the same eps objective and the same
cache. A loss that close is not a reliable proxy for generation quality: the 64-image classifier
means at those two checkpoints are 0.417 and 0.5248.

## Method and encoder

Training minimises the noise-prediction loss of Ho et al. on latents, not pixels. The encoder is the
SD-2 VAE (`Manojb/stable-diffusion-2-base`), frozen, with the checkpoint's `scaling_factor` applied
in `vae.py`. Each training latent is one `latent_dist.sample()`, so the target includes the VAE
posterior noise. The schedule is linear, beta from 1e-4 to 0.02, T=1000. The network predicts eps.
Time is fed as `(t_idx + 0.5) / T`, in both `train_ddpm.py` and `ddpm.time_input`. The sampler is
ancestral. The mean is `(z - beta_t / sqrt(1 - alpha_bar_t) * eps) / sqrt(alpha_t)`. For t > 0 the
variance is `beta_t * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)`. Nothing is distilled and no step
is skipped. The grader timed 140 seconds for 1,024 images.

The UNet is the residual network in `models.py` with `down=True`. A 3x3 convolution lifts the
4-channel latent to 112 channels. Block d1 runs at 42x42. A stride-2 convolution, kernel 4 and
padding 1, halves the map to 21x21 because 42 is even. Blocks d2 and mid run there. A transposed
convolution returns to 42x42 and is concatenated with the skip from d1, then block u2 concatenates
the original 112-channel map before a 1x1 projection back to 4 channels. Each block is two 3x3
convolutions, GroupNorm with 8 groups, SiLU, a bias from the timestep embedding, and a residual add.
Attention is off. The constructor rejects attention and downsampling together, so this run did not
try both. A forward pass on 4x42x42 returns 4x42x42.

The checkpoint records `method=ddpm`, `pred=eps`, `schedule=linear`, `latent_size=42`, `res=336`,
`base=112`, `attn=false`, `down=true`, `batch=256`, `accum=4`, `step=59999`, and a noise-loss EMA of
0.1261. The stored tensors are float16 and are cast back to float32 on load. The file is 12,937,898
bytes, about 12.3 MiB. This commit contains that EMA only. `vae.pt` and `vae_mnist.pt` are omitted.

## Data

The course dataset consists of synthetic hot-dog images. The training split contains 9,000 images.
Each image is resized to 336x336 and converted to a tensor in [0, 1]. Before encoding, the VAE input
is mapped to [-1, 1]. One posterior sample is drawn per image, multiplied by the VAE scaling factor,
and cached as a 4x42x42 latent. No data augmentation, text conditioning, or class conditioning is
used.

The training set is class 55 of the public classifier. Images are encoded in batches of 16. The
cache was built at that batch size; this repository does not contain a log of a larger encode batch.
The cache mean is 0.0240 and the standard deviation is 0.9178. The flat 336 run used this same
cache, so the comparison above is not a new encoding. The grader receives 112x112 RGB images. The
336 decode is an intermediate.

## Training budget

| | |
|---|---|
| steps | 60,000, from step 0 |
| batch | 256 per step, microbatch 64, accum=4 |
| optimiser | AdamW, learning rate 2e-4, default betas |
| EMA | 0.999, once per optimiser step |
| objective | eps, linear beta 1e-4 to 0.02, T=1000 |
| resolution | encode at 336, write 112 |
| wall clock | 15:01 to 16:40 UTC, 30 Oct 2026 |
| hardware | HX3 H200 slice, 28 GB requested |
| memory, step 0 | 2,638 MB allocated |
| memory, probe | 5,687 MB, and that probe also encoded |
| noise loss | 1.1987 at step 0, 0.1261 at step 59,999 |
| weights | b336_ddpm_down_60k/ema.pt, float16 |
| parameters | 6,461,044 |
| sampling | 1,000 steps; grader took 140 s for 1,024 |

The submitted run does not match the argparse defaults. Those defaults are `res` 112, `base` 128,
`down` off, `accum` 1, `encode-batch` 128, and a 112 cache. The run that produced this EMA was:

```
python train_ddpm.py --steps 60000 --batch 256 --accum 4 --encode-batch 16 --encode sample --res \
336 --base 112 --down --latent-cache ./_data/sd2_latents_336_train.pt --schedule linear --pred eps \
--beta-start 0.0001 --beta-end 0.02 --out checkpoints/b336_ddpm_down_60k/resume.pt
```

The wall-clock figure is about 1 hour 39 minutes and includes the snapshot evaluations. `nvidia-smi`
on that slice reported 26,703 MiB. The loss is averaged across the four microbatches before
`backward`, and the EMA is not updated on the intermediate microbatches. Snapshots every 10,000
steps were used for the local curve and are not in the scored tree. The flat 336 run, on 27 October
on the same kind of slice, took about 1 hour 55 minutes and finished at a noise loss of 0.125. That
log records a peak of 14,337 MB allocated. This stride-2 run did not record a peak over the whole
training, only 2,638 MB at the first logged step and 5,687 MB on a one-step probe that also encoded
the cache. Those are different measurements, so they are not compared.

## What the challenge records

Part 3 scores the mean of the public classifier, multiplied by one minus the duplicate fraction, and
a CMMD against the real hot dogs. Each is mapped through the published anchors and the two mapped
scores are combined by a geometric mean, then scaled by an efficiency factor of the committed weight
files. The classifier anchors used here are 0.055 mapping to 0, 0.092 to 50, and the dataset level
0.4656 to 90. The CMMD anchors are 7.10 to 0, 4.09 to 50, and the staff reference 0.76 to 90. Above
the top anchor the grader continues the map toward 100. Efficiency is 100 at 4 MB and 50 at 25 MB.
Runtime is recorded and not scored.

The rows that carry the argument are these. One row is kept for each model. Repeated rolls, and the
lower flow scores, are not given a row each.

| commit | what changed | P(hot dog) | CMMD | weights | Part 3 |
|---|---|---:|---:|---:|---:|
| `580c25df` | Part 1 VAE, from scratch | 0.0054 | 6.614 | - | 0.0 |
| `daae1c0` | best 112 rectified flow | - | - | - | 15.9 |
| `5e6fe7c` | 112 eps-DDPM, flat, base 128 | 0.2375 | 1.918 | - | 16.9 |
| `6a817b1` | 112 v-prediction, same net | - | - | - | 16.5 |
| `01a9adc` | 224 eps-DDPM, flat, best roll | 0.3521 | 0.798 | 16.7 MB | 19.9 |
| `9a27fb6b` | 336 eps flat, base 128, best | 0.4328 | 1.024 | 16.7 MB | 20.7 |
| `25183e68` | 336 eps, stride-2, base 112 | 0.5230 | 0.749 | 17.1 MB | 22.8 |
| `32d03489` | same EMA, Part 1 weights removed | 0.5172 | 0.764 | 12.3 MB | 23.0 |

Efficiency on `9a27fb6b` and `25183e68` moved from 69.8 at 16.7 MB to 68.9 at 17.1 MB. The EMA was
about 0.4 MiB larger, and both commits still included `vae.pt` and `vae_mnist.pt`. Removing those
two files leaves the 12.3 MiB EMA. Efficiency on `32d03489` is 80.1, and the mark is 23.0/25. The
quality change from 20.7 to 22.8 dominates that older size gap. A float32 copy of a 6.26M
network would have been about 25 MB for the UNet alone, the efficiency anchor of 50, so the
submitted EMA is float16 and the optimiser state is not committed.

The official mean of 0.5230 sits above the 64-image reconstruction figure of 0.501 at 336. The two
checks use different sample sizes, so this is not a claim that generation has passed the VAE. The
contact sheet still contains geometric errors the training images do not. The course images are
synthetic. With the VAE and the 336 resize held fixed between `9a27fb6b` and `25183e68`, CMMD falls
from 1.024 to 0.749, which is evidence that the earlier CMMD damage was not only the encoder.

## Known failure modes

The contact sheet is 16 images from this EMA, one ancestral draw, resized to 112. They were not
chosen by the classifier, and the highest-probability image was not kept. On this sheet the plates
and toppings differ, which agrees with a duplicate fraction of zero on the 64-image check and with
diversity 1 on the official 1,024. The errors on the same sheet are geometric, and they are not rare
in these 16 frames.

- Several sausages are fused or doubled, so the layout has two fillings in one bun.
- One bun closes over the filling instead of holding it.
- Several plates break into hard-edged fragments that do not belong to a single ellipse.
- One sausage is far too small for its plate.

A mapped classifier score of 100 does not contradict those frames. The metric is a mean probability.
The coarse 21x21 path is a plausible place for a duplicated layout to be locked in, with the
full-resolution skip then painting texture on the wrong shape, but that is a reading of the
architecture against the sheet, not a measurement of which layer caused which frame.

Sixteen samples from the submitted stride-2 EMA.

![](figures/ddpm_b336_down_samples.png)

The flat 336 sheet is `figures/flow_b336_ddpm_samples.png` and the 224 sheet is
`figures/flow_b224_ddpm_samples.png`. Neither is the output of this checkpoint.

Earlier stride-2 runs do not contradict the table above. `933fa36` (14.2), `f032214` (13.7) and
`5db97c7` (12.3) were rectified flow on a 14x14 latent, and `5db97c7` also changed the width and
added attention in the same run. The flow line peaked at 15.9 and was stopped after the flat 112
eps-DDPM scored 16.9.

A 512x512 encoding was trained with the flat network, not this one: 60,000 steps, batch 256 split
into four microbatches, latent 4x64x64, peak allocated 8,345 MB during training, about 4.5 hours. On
one seed of 64 images the means were 0.1785, 0.1909, 0.2510, 0.2791, 0.3005 and 0.2977 at steps
9,999 through 59,999. The best of those, 0.3005, is below the flat 336 file's local 0.417. Commit
`fc8581c` pointed `generate.py` at that EMA. The runner reported that generation failed and recorded
no score. The preview contains no Python traceback and no out-of-memory line, so the cause is not
established. A memory failure while decoding 512x512 at the default batch of 64 is a plausible
cause, because the 336 model completed 1,024 images at that same batch, but it remains a guess. The
batch was left at 64. The 512 file is not the generator in this commit. The 512 reconstruction of
real images scored 0.538 on the same 64-image classifier check, and the flat network's local samples
did not approach that figure.

`figures/leaderboard.png` is the required Part 1 row for `580c25df`, mean P(hot dog) 0.0054 and CMMD
6.614, which scores 0.0/25. It is a from-scratch VAE and is not this generator. `da03338` is the
efficiency failure: the generator was the 112 eps EMA, and committing the latent caches and every
earlier EMA pushed the tree to about 477 MB.

## Other scored rows

Earlier flow submissions scored from 12.3 to 15.9, including the stride-2 flow runs, and are not
listed again. The flat 336 file scored 20.4 to 20.7. `b24f482`, `52d222f` and `b2503a2` are further
rolls of that file at 20.6. CMMD stayed near 1.02 while P(hot dog) moved from 0.4088 to 0.4328, so a
gap of 0.2 between two rolls of one file is not a new model. After `25183e68` the same EMA was
resubmitted with card edits only. Those marks were 22.5, 22.6, and 22.8. `cba5f2f` is the 22.6 row
with CMMD 0.777. A later card-only submission scored 22.7. Its classifier mean and CMMD are not in
the stored previews.

## External code and pretrained weights

The SD-2 VAE weights are `Manojb/stable-diffusion-2-base`, loaded with Diffusers and frozen. The
dataset loader and the public classifier are `icl_dl_cw2_utils` via `courseutils.py`. The UNet and
`generate.py` started from the course starter. The linear beta schedule and the ancestral sampler
follow Ho et al., Denoising Diffusion Probabilistic Models. The v-objective tried in `6a817b1` is
the public Stable Diffusion 2 scheduler setting and is not used here. The logit-normal time draw
tried in `710b47a` is the one described by Esser et al., Stable Diffusion 3. CMMD is the metric of
Jayasumana et al., Rethinking FID; it is computed by the grader, not by this repository. This is not
a port of another student's code. The 224 run was trained on a Dojo T4. The flat 336 run and this
stride-2 run were trained on the HX3 H200 slice. The flat-run numbers were checked against
`logs/train_ddpm_336.log` and the previews `CourseWorkPreview/zw726-6d483a9b-preview.pdf`,
`CourseWorkPreview/zw726-fc69d80e-preview.pdf`, `CourseWorkPreview/zw726-dfb1f9cc-preview.pdf` and
`CourseWorkPreview/zw726-9a27fb6b-preview.pdf`. The 512 attempt is
`CourseWorkPreview/zw726-fc8581c1-preview.pdf`. The 22.8 row is
`CourseWorkPreview/zw726-25183e68-preview.pdf`.

## Generative AI Usage Declaration

I was primarily responsible for writing the coursework code and the main content of both model
cards. Generative AI (Grok 4.7 via Cursor) was used to assist with drafting and reviewing selected
parts of the work, identifying potential bugs and logical inconsistencies, and improving clarity,
grammar, consistency, and coverage of the coursework requirements.

All AI-generated suggestions were reviewed before being incorporated. I conducted the model training
and evaluated the experimental results myself. I take full responsibility for the final code,
results, analysis, and report.