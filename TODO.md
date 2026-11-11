# Handoff

This file is for the next machine. Read it before `GenAI_Coursework.pdf` and `MODEL_CARD.md`. Do not rely on chat history. Reply to the user in Simplified Chinese. Keep this file in English.

## Grading-PDF limits (Bernhard, 2026-11-03, Ed #29 and #31)

Read this before editing `MODEL_CARD.md` or `MODEL_CARD_VAE.md`. Commit `82bde4e` already rewrote both cards to these limits. Do not put long lines, Greek letters, or a ninth image back. The grading PDF prints each model card as monospace source. It does not render Markdown. Leave `**` and `#` as typed.

- Keep every line to 100 characters or fewer. The PDF cuts the rest, so a long paragraph stops mid-sentence. Break lines. A single newline still reads as one paragraph on GitLab.
- Use plain ASCII: `beta`, `eps`, `mu`, `sigma^2`, `pi`, `x`, `->`, `1/2`, `sum`, `sqrt`. Greek letters and math symbols print as question marks. In the `07cdeef` preview, `beta-VAE` had already become `?-VAE`.
- Each card includes at most 8 images. Anything beyond that is left out of the "Figures referenced" section. Combine related plots into one image, or mention a path in backticks instead of an image link.
- Write images as `![](figures/name.png)`. Do not put a title inside the brackets. Paths are relative to the repository root. No spaces in file names. PNG or JPEG only. Not SVG, WebP, GIF, or Git LFS. A referenced image that is not in the repository is replaced by a missing-figure note.
- The files must be named exactly `MODEL_CARD.md` and `MODEL_CARD_VAE.md` at the repository root.
- `figures/leaderboard.png` is printed on its own by P6. Do not spend one of the eight slots on it. The eight Part 1 images are the MNIST curves, reconstructions, prior samples, interpolation, and t-SNE, the hot-dog curves and reconstructions, and `figures/hotdog_samples_interp.png`.

## What to do now

The current generator is a 336 eps-DDPM with one downsample stage. Weights: `checkpoints/b336_ddpm_down_60k/ema.pt`, float16, `base=112`, `down=True`, step 59999, `latent_size=42`, loss 0.1261, 6,461,044 parameters. `generate.py` defaults to it. The flat `b336_ddpm_60k/ema.pt`, `b224_ddpm_60k/ema.pt`, and `b512_ddpm_60k/ema.pt` stay on disk and are not in the scored tree. `vae.pt` and `vae_mnist.pt` are also omitted. The scored tree is the one EMA, about 12.3 MB, efficiency 80.1.

The best official score of the flat network `b336_ddpm_60k/ema.pt` is **20.7/25** on `9a27fb6b`, 2026-10-28 14:44 UTC, rank 5/109. P **0.4328**, diversity 1, classifier 86.5, CMMD **1.0236**, distributional 86.8, geometric mean 86.66, weights 16.7 MB, efficiency 69.8, 183 seconds, final 82.73. The preview "21/25" is rounded; use **20.7**. `b24f482`, `52d222f`, and `b2503a2` are other rolls of that file, all 20.6. `dfb1f9c` is 20.5. Bernhard said a gap inside 0.2 marks is not evidence that the model improved. `fc69d80` is another roll, 20.4, P 0.4154, CMMD 1.0723, rank 6/104. `6d483a9` was the first, 20.4, P 0.4088, CMMD 1.0352, rank 19/103. That flat EMA is no longer the generator.

The stride-2 file scored **22.6/25** on `40c3e03`, P 0.5197, 2026-10-30 20:02 UTC. The same file scored **22.8/25** on `25183e68`, 2026-10-30 20:03:25 UTC, rank 5/122. P **0.5230**, diversity 1, classifier **100.0**, CMMD **0.7490**, distributional **91.6**, geometric mean **95.70**, weights **17.1 MB**, efficiency **68.9**, 140 seconds, final **91.23**. That preview's "23/25" is rounded; the row is 22.8. The best official score is **23.0/25** on `32d03489`. The two commits share one EMA blob. The 2026-11-01 card edits only changed wording: the receptive field is a theoretical count, not a causal proof; the 336 comparison is approximately parameter-matched (`base` 128 and 112 together); the 64-image check is one seed; the 512 generation failure is not a confirmed out-of-memory. The VAE card says summed MSE is a scaled fixed-variance Gaussian NLL, a non-zero KL does not by itself rule out posterior collapse, and the t-SNE is a visualisation. Marking a card-only commit draws a new batch of 1024 images, and the score can move in the 22.6 to 22.8 band already seen. If a new roll is clearly below 22.6, switch LabTS back to `25183e68`. That score is cached, and the generator is this stride-2 EMA. Do not mark `40c3e03`: that card described the generator as the 20.7 flat weights.

512 was trained on its own. Do not submit it again. The best local 64-image means were 0.3005 at 50k steps and 0.2977 at 60k, both below 0.4166. `fc8581c` pointed at those weights. Generation failed on the grader and no score was recorded. Scored images stay 112x112.

`01a9adc` scored **19.9/25**, 2026-10-24 11:50 UTC, rank 20/93. The "20/25" on `CourseWorkPreview/zw726-01a9adc5-preview.pdf` is rounded; use **19.9**. P 0.3521, diversity 1, classifier 77.9, CMMD 0.7977, distributional 89.5, geometric mean 83.49, weights 16.7 MB, efficiency 69.8, 93 seconds, final 79.71.

That is the same generator as `0d63120` (19.7, 11:20 UTC the same day, rank 20/91). The git blobs of `generate.py` and `checkpoints/b224_ddpm_60k/ema.pt` match. Relative to `0d63120`, `01a9adc` only changed the model card, this `TODO.md`, the training log, and the 19.7 preview PDF. 19.7 to 19.9 is a new draw of 1024 images (P 0.3387 to 0.3521, CMMD 0.8236 to 0.7977), not a new model.

Do not switch the marked commit back to `0d63120`, `db04500`, `01a9adc`, or `fc8581c` as the final submission. The first three use the 224 generator and scored 19.7 or 19.9. `fc8581c` is 512, generation failed, and there is no score. The 19.9 on `01a9adc` is cached. The commit marked on LabTS at the deadline sets Part 1, Part 2, and Part 3.

Do not mark: `da03338` (15.0, archived weights destroyed efficiency), `6a817b1` (16.5), `5e6fe7c` (16.9), `daae1c0` (15.9), `f032214`, `933fa36`, `56d62ad`, `8636ad8`, `710b47a`, `5db97c7`, `fc8581c` (generation failed).

The 512 round is finished and the result was negative. Do not point `generate.py` at 512 again. The H200 is on Imperial HX3, not on this GPU Dojo T4.

## Jiankang's three suggestions (2026-10-30)

Ranked by usefulness. Bernhard said another 1 to 2 marks is not worth the remaining time, and the model-card argument is worth more. Item 1 is trained and scored 22.8, later 23.0 after the Part 1 weights were removed. Do not train again.

1. **Done. This is the current generator.** One downsample and upsample with a skip, on the eps-DDPM. The 336 latent is 42x42, so the coarse scale is 42 to 21 to 42. Eps, linear beta from 1e-4 to 0.02, effective batch 256, and 60k steps were unchanged. `down=True` and `base=128` is 8,354,436 parameters. The run used `base=112`, 6,461,044 parameters, and the forward output is still 4x42x42. Local 64 images at step 59999 scored 0.5248. The official 1024 scored 0.5230. The flow downsample results on 14x14 (14.2, 13.7, 12.3) do not contradict this. Do not run the command below again:

```bash
PYTHONUNBUFFERED=1 python train_ddpm.py --steps 1 --batch 256 --accum 4 --encode-batch 16 --encode sample --res 336 --base 112 --down --latent-cache ./_data/sd2_latents_336_train.pt --schedule linear --pred eps --beta-start 0.0001 --beta-end 0.02 --out checkpoints/b336_ddpm_down_60k/resume.pt
```

Only change `--steps 1` to 60000 if `peak_mb` is clearly under 26703. Use `b336_ddpm_down_60k`. Do not overwrite `b336_ddpm_60k/ema.pt`.

2. **Done. Do not change it.** The submitted EMA is float16. The scored tree is that file only, about 12.3 MB, efficiency 80.1. `vae.pt` and `vae_mnist.pt` are not in it. The same network in float32 would be about 25 MB for the UNet alone, and that anchor multiplies by 0.925. Do not enlarge the network to chase 24.

3. **Cannot be done locally.** He suggested measuring CMMD of reconstructions at 224 and 336, to separate the frozen VAE plus resize from the generator. This repository has no CMMD implementation. That number exists only on the grader. Classifier reconstructions already exist: 0.380 at 224 and 0.501 at 336. Do not write a homemade CMMD that will not match the official one.

## Repository and machines

- Course COMP 70113, login zw726. Repository `gitlab.doc.ic.ac.uk:lab2627_autumn/70113_VAEs_and_the_hot-dog_challenge_zw726`. Mark a commit on LabTS. The grader runs only `python generate.py --out DIR --n 1024`. The board is anonymous. Search by hash: https://gpudojo.doc.ic.ac.uk/leaderboard/
- Current generator: `checkpoints/b336_ddpm_down_60k/ema.pt`. The default `--ckpt` in `generate.py` already points there. Float16, cast back to fp32 on load. `method=ddpm`, `pred=eps`, `schedule=linear`, `latent_size=42`, `res=336`, `base=112`, no attention, `down=True`, 6,461,044 parameters, step 59999, noise loss 0.1261. Sampling runs T=1000 on 4x42x42, with the middle at 21x21, decodes to 336, then bilinear resize to **112**. Scored images must be 112x112 RGB. The flat `b336_ddpm_60k/ema.pt` stays on disk. Its directory is gitignored. Do not commit it again.
- The scored submission does not include `vae.pt` or `vae_mnist.pt`. `generate.py` does not load them, and they counted toward the efficiency size. Keep `figures/leaderboard.png`.
- `figures/leaderboard.png` is the Part 1 row for `580c25df`, score 0.0. Do not change the path and do not replace it with a Part 2 screenshot.
- A clone of `master` does **not** contain latent caches or old EMAs. They are in `da03338`. Check them out when needed and **do not commit them again**:

```bash
git checkout da03338 -- _data/sd2_latents_224_train.pt _data/sd2_latents_train.pt
git restore --staged _data
```

  The 224 cache is `(9000, 4, 28, 28)`, encoded with `sample()`. The 112 cache is `(9000, 4, 14, 14)`. `.gitignore` ignores `_data/`, `checkpoints/b128_*/`, `checkpoints/b192_*/`, `checkpoints/**/ema_*.pt`, and `resume.pt`. `da03338` committed all of those into the scored tree and the official score fell to **15.0** (P 0.2392). Efficiency is computed from committed weight size. About 477 MB drives efficiency to 0 and leaves only the 0.85 factor.
- A new generator submission keeps **one** generator EMA. Do not add `vae.pt` or `vae_mnist.pt` back. The model card, the default weight in `generate.py`, and that EMA must be the same model. If the card and the code disagree, Part 2 A1 (6 marks) is lost.
- Preview PDFs are in `CourseWorkPreview/`. Flat 336 rolls include `zw726-6d483a9b-preview.pdf` (20.4), `zw726-fc69d80e-preview.pdf` (20.4), `zw726-dfb1f9cc-preview.pdf` (20.5), and `zw726-9a27fb6b-preview.pdf` (20.7). The stride-2 result is `zw726-25183e68-preview.pdf` (22.8). The best result is `zw726-32d03489-preview.pdf` (**23.0**). The 512 failure is `zw726-fc8581c1-preview.pdf`, with no score. The two 224 rolls are `zw726-01a9adc5-preview.pdf` (19.9) and `zw726-0d631207-preview.pdf` (19.7). The 25183e68 preview's "23/25" is rounded; that row is 22.8. Human marks for Part 1 and Part 2 are blank in the preview. Only Part 3 is filled in.
- Logs: `logs/train_ddpm_224.log` is the full 19.7 training run. Earlier logs are `logs/train_ddpm_b128.log` (112 eps, 16.9) and `logs/train_ddpm_v_b128.log` (v-prediction, 16.5).
- Environment: `.venv`, Python 3.12. If the VAE safetensors load fails, the code retries with `use_safetensors=False` and images still generate. A missing `accelerate` package is only a warning. `selfeval.py` takes a positional directory, not `--dir`. The hot-dog class is 55.
- Do not change the git config. Pushing `master` may need the user to approve a card. Do not `--force`. Do not amend a commit that has already been pushed.
- GitHub is a private interviewer copy, `github.com/VincentLucifer/70113_VAEs_and_the_hot-dog_challenge_zw726`. It cannot store the full history because an old commit contains a 108 MB latent cache. `~/bin/push-hotdog-both.sh` pushes GitLab, then publishes a snapshot on GitHub. That snapshot drops `TODO.md` and uses the bilingual interviewer README. Do not `git push github master` from this full history.

## 336: the flat network was submitted, and so was the stride-2 network

Do not start more training. The notes below are the H200 record, kept so the next machine does not repeat the setup.

How the H200 was opened (checked 2026-10-27):

- The machine is Imperial HX3, https://runai.hx3.hpc.ic.ac.uk , NVIDIA Run:AI. Teaching project `doc-cluster-exploration-teaching` gives a slice of an H200: 14 GB by default, 28 GB maximum. A request above 28 GB, or for the whole GPU, is rejected. Off campus, connect Zscaler first. The physical card is 141 GB. This project cannot take the whole card.
- The T4 on this Azure VM times out on port 443 to that address. Do not run the install script here, and do not try to log into the cluster from here. `.venv` and the local cache do not travel to the H200.
- The user's computer is Windows. Help, top right, Researcher Command Line Interface, Windows, **AMD64 (Intel)**. A system type of x64 is that build. Only Snapdragon / ARM uses ARM64. Rename the file to `runai.exe`, put it on PATH, open a new terminal, and check `runai version`.
- The Bearer token in the install command expires in about 15 minutes. Do not commit it and do not paste it into chat. Copy a new one from the web page when it expires.
- A directly downloaded `runai.exe` on Windows has no addresses stored. First `runai config set --cp-url https://runai.hx3.hpc.ic.ac.uk --auth-url https://runai.hx3.hpc.ic.ac.uk`, then, in the documented order: `runai login`, `runai config project doc-cluster-exploration-teaching`, `runai project list`. The example job is appendix A.2 of `GenAI_Coursework.pdf`: `runai training submit`, image `pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime`, and `--large-shm` is required. Pass `--gpu-memory` only when more than the default 14 GB is needed, and do not exceed 28.
- Clone this repository inside the H200 container, then train from the recipe below. Take the 224 and 112 caches from `da03338`. A 336 run needs a new encode.
- Checked 2026-10-27: `runai-cli/2.25.9`. `--gpu-memory-request 28G` allocates **26703 MiB** (that is 28 GB). `nvidia-smi` reports an NVIDIA H200. Without the flag the cap is 14 GB, which is unlikely to hold 336 at batch 256. The probe job `hotdog-check` has finished. The long-lived job `hotdog-dev` holds this 28 GB with `sleep infinity`. Closing PowerShell does **not** stop it.

## A new PowerShell window

The machine has two prompts. Do not paste a command into the wrong one.

- `PS C:\...>` is Windows. Only `runai ...` belongs there.
- `root@hotdog-dev-0-0:/workspace#` is the H200 container. `git`, `pip`, and `python` belong there.
- PowerShell splits quotes. Do not put a quoted `python -c` after `runai training submit ... --command`. That is how `hotdog-check` failed the first time on 2026-10-27. Run complicated commands after entering the container.
- Off campus, connect Zscaler first.

In a new window, confirm the job is still there, then enter it:

```powershell
runai project set doc-cluster-exploration-teaching
runai training standard describe hotdog-dev
runai training standard bash hotdog-dev
```

If `describe` does not show Phase `Running`, or bash says the job does not exist, delete the old job and submit one that does not exit:

```powershell
runai training delete hotdog-dev
runai training submit hotdog-dev --image pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime --large-shm --gpu-memory-request 28G --command -- sleep infinity
runai training standard bash hotdog-dev
```

Run `runai login` again only if the new window says it is not logged in. The address is already in the local config: `https://runai.hx3.hpc.ic.ac.uk`.

The repository was not yet cloned in the container. GitLab does not accept the college password. Username `zw726`. The password is a Personal Access Token with scope `read_repository`. Do not commit the token and do not paste it into chat. The password is not shown while typing.

```bash
rm -rf 70113_VAEs_and_the_hot-dog_challenge_zw726
git clone https://gitlab.doc.ic.ac.uk/lab2627_autumn/70113_VAEs_and_the_hot-dog_challenge_zw726.git
cd 70113_VAEs_and_the_hot-dog_challenge_zw726
pip install -r requirements.txt
```

After the clone, run one step and read `peak_mb`. Stop on `CUDA out of memory`. Do not start 60k steps directly.

```bash
PYTHONUNBUFFERED=1 python train_ddpm.py --steps 1 --encode sample --res 336 --latent-cache ./_data/sd2_latents_336_train.pt --schedule linear --pred eps --beta-start 0.0001 --beta-end 0.02 --out checkpoints/b336_ddpm_60k/resume.pt
```

Change `--steps 1` to the default 60k only if `peak_mb` at `step 0/1` is clearly under 26703. The container disk disappears with the job. Do not `runai training delete hotdog-dev` after a 60k run until `ema.pt` has been copied out.

The recipe matches the 224 weights in `01a9adc` / `0d63120`. Do not change anything else at the same time:

- eps prediction, linear beta from 1e-4 to 0.02, T=1000
- flat UNet, `base=128`, `attn=False`, `down=False`
- 60k steps, AdamW 2e-4, EMA 0.999, `sample()` encoding, no optimal transport
- images at 336. SD-2 downsamples by 8, so the latent is **4x42x42**. New cache `_data/sd2_latents_336_train.pt`. Do not write it into `sd2_latents_224_train.pt` or `sd2_latents_train.pt`
- weights `checkpoints/b336_ddpm_60k/resume.pt`. `train_ddpm.py` already has `--res`
- each update is still 256 images. `train_ddpm.py` has `--batch` and `--accum`: `--batch 256 --accum 4` looks at 64 images four times, then updates. At 336 and batch 256 the allocated peak was 14337 MB, and the allowance is only 26703 MiB. Probe 512 first with `--batch 64 --accum 4 --encode-batch 4`. Do not request the whole GPU
- resize the local 64 images to 112 before the classifier. `evaluate_snapshots` already resizes. `generate.py` reads `latent_size` from the checkpoint and defaults to 14 when the key is missing, so old 112 weights still sample
- switch the default weight in `generate.py` and submit only if the 64-image classifier is **clearly above the current official 0.3521**. On the 224 round the local 64 scored 0.372, and the two official draws were 0.3387 and 0.3521, so the local number ran about 0.02 high. A local score next to 0.3521 is not enough; keep `01a9adc` marked. Noise loss cannot be compared with 0.132 from the 112 round or 0.126 from the 224 round, because the latent size differs
- 336 was already submitted. `6d483a9` scored 20.4 officially. The model card records that run. If a later round changes the generator, it is still one new float16 EMA, the old EMA is removed from the tree, and `generate.py` and the model card change together. Do not add `vae.pt` or `vae_mnist.pt` back. Keep `figures/leaderboard.png`

Why 336, rather than more training at 224: the classifier was behind, not CMMD. That round's CMMD of 0.798 was already next to the staff anchor of 0.76 (distributional score 89.5). Classifier 0.3521 maps to 77.9. The dataset anchor is 0.465. Reconstructions of the same real images scored 0.233 at 112, 0.380 at 224, 0.501 at 336, 0.483 at 448, and 0.538 at 512. The two official 224 scores, 0.339 and 0.352, were already near the 224 reconstruction of 0.380. More steps at 224 will not reach the dataset's 0.465. The best official 336 score at that time was `dfb1f9c`: P 0.4166, CMMD 1.024, 20.5. Reconstruction classifiers are 0.501 at 336, 0.483 at 448, and 0.538 at 512. The flat 512 network finished training: local best 0.3005, and official `fc8581c` failed during generation. Do not submit 512 again, and do not bind it to downsampling, width, or attention in one run.

On the T4, 224 used batch 256, peaked at 7032 MB, took about 14.5 minutes per 1000 steps, and about 14.5 hours for 60k (23 Oct 19:59 UTC to 24 Oct 10:29 UTC). The 336 latent area is about 2.3 times the 224 latent.

## Official scores

Diversity is 1 except for Part 1, which is 0.9600. Use CHALLENGE MARKS in the preview, not the rounded "N/25".

| commit | model | P(hot dog) | CMMD | weights | marks | rank |
|---|---|---:|---:|---:|---:|---:|
| `580c25df` | scratch VAE | 0.0054 | 6.614 | 4.7 MB | 0.0 | 82 |
| `1192b8f` | flat 128 flow, uniform t | 0.1893 | 2.389 | 28.6 MB | 15.1 | 29 |
| `56d62ad` | same EMA, resampled | 0.1927 | 2.310 | 28.6 MB | 15.2 | 28 |
| `8636ad8` | flat 192 flow, float16 | 0.1815 | 2.357 | 30.9 MB | 15.0 | 30 |
| `daae1c0` | flat 128 plus 14x14 attention | 0.1932 | 2.186 | 17.2 MB | 15.9 | 27 |
| `5e6fe7c` | 112, DDPM eps, linear beta | 0.2375 | 1.918 | 16.7 MB | 16.9 | 27 |
| `6a817b1` | 112, v-prediction, scaled-linear beta | 0.2144 | 1.942 | 16.7 MB | 16.5 | 28 |
| `0d63120` | 224, DDPM eps, linear beta | 0.3387 | 0.824 | 16.7 MB | 19.7 | 20 |
| `01a9adc` | same 224 EMA, resampled | 0.3521 | 0.798 | 16.7 MB | 19.9 | 20 |
| `6d483a9` | 336, DDPM eps, linear beta | 0.4088 | 1.035 | 16.7 MB | 20.4 | 19 |
| `fc69d80` | same 336 EMA, resampled | 0.4154 | 1.072 | 16.7 MB | 20.4 | 6 |
| `dfb1f9c` | same flat 336 EMA, resampled | 0.4166 | 1.024 | 16.7 MB | 20.5 | 6 |
| `9a27fb6b` | same flat 336 EMA, best roll | 0.4328 | 1.024 | 16.7 MB | 20.7 | 5 |
| `fc8581c` | 512, same flat network, generation failed, no score | - | - | 16.7 MB | - | - |
| `40c3e03` | 336, one downsample, base 112 | 0.5197 | - | 17.1 MB | 22.6 | - |
| `25183e68` | same stride-2 EMA, resampled | 0.5230 | 0.749 | 17.1 MB | 22.8 | 5 |
| `32d03489` | **same EMA, Part 1 weights removed. Best official score** | **0.5172** | **0.764** | **12.3 MB** | **23.0** | **23** |
| `710b47a` | flat 128, logit-normal t | 0.1901 | 2.535 | 28.6 MB | 14.9 | 31 |
| `933fa36` | width 128, downsample only, 40k steps | 0.1505 | 2.881 | 20.7 MB | 14.2 | 32 |
| `f032214` | same downsample run, 60k steps | 0.1322 | 3.057 | 20.7 MB | 13.7 | 33 |
| `5db97c7` | width 192, downsample plus attention | 0.1057 | 3.592 | 41.8 MB | 12.3 | 37 |
| `da03338` | archived caches and old EMAs committed together | 0.2392 | - | large | 15.0 | - |

`0d63120`: classifier 76.4, distributional 89.2, geometric mean 82.58, efficiency 69.8, 106 seconds, final 78.84. `01a9adc` is another roll of the same weights: classifier 77.9, distributional 89.5, geometric mean 83.49, efficiency 69.8, 93 seconds, final 79.71, **19.9**. Local 64 images scored 0.372. The two official draws were 0.3387 and 0.3521, so the local number was high. Relative to 16.9, classifier 65.6 to 77.9 and CMMD 1.918 to 0.798 were real gains.

224 local steps: 0.261 at 10k, 0.321 at 20k, 0.340 at 30k, 0.365 at 40k, 0.368 at 50k, 0.372 at 60k. The submitted file is the last step.

The evening-of-the-23rd leaderboard screenshot is not the roughly 19-mark staff reference in the specification. Rank 1: P 0.5102, CMMD 0.320, 3.7 MB, 24.9. Rank 2: the same images, 15.7 MB, 23.9. Rank 3: P 0.4872, CMMD 0.286, 15.7 MB, 23.3. The staff reference in the specification is about 19/25, with a CMMD anchor of 0.76. Our 20.4 was already past that reference. 24.9 needs both a higher classifier and a much lower CMMD. There is no evidenced path that promises that score.

Anchors: classifier 0.055 to 0, 0.092 to 50, 0.465 (the dataset itself) to 90. CMMD 7.10 to 0, 4.09 to 50, 0.76 to 90. Geometric mean, so one weak side pulls the total down. Efficiency: 100 at 4 MB or below, 50 at 25 MB, 0 at 150 MB or above. Between 4 and 25 MB, `E = 100 - (MB-4)/21*50`, then multiply by `0.85 + 0.15*E/100`. File size is a small part of the challenge mark.

## What was tried

Official-score order: 0.0, 15.1, 12.3, 14.9, 15.2, 15.0, 15.9, 14.2, 13.7, 16.9, 16.5, 19.7, 19.9, 20.4, 20.4, 20.5, 20.7, 22.6, 22.8. 19.9 is a new draw of 1024 images from the 19.7 224 weights. 20.4 through 20.7 are rolls of one flat 336 file. The best is `9a27fb6b`, P 0.4328, CMMD 1.024, 20.7. 22.6 and 22.8 are one stride-2 EMA while the Part 1 weights were still committed. The best is `32d03489`, P 0.5172, CMMD 0.764, 12.3 MB, 23.0. `fc8581c` at 512 produced no score.

- On flow, the trials were step count, logit-normal, width 192, 14x14 attention, downsample only, and `mean()` encoding. The classifier stayed near 0.19. Most of the 15.9 versus 15.2 gap for attention was the float16 file size.
- The textbook 112 DDPM (eps, linear beta 1e-4 to 0.02) moved the score from 15.9 to 16.9. P 0.2375 sat next to the 112 reconstruction classifier ceiling.
- SD2 v-prediction plus scaled-linear beta 0.00085 to 0.012, on the same 112 network, scored 16.5 officially and was worse on both metrics. A loss of 0.476 and an eps loss of 0.132 are not the same objective.
- Eps-prediction at 224 raised the classifier and CMMD together. The flat 336 network raised only the classifier and made CMMD worse. One downsample at 336 is the later change that moved both past the anchors.
- Sampling steps were not the limit. On the 15.2 weights, Heun from 25 to 400 steps all scored 0.224 on the classifier. Flow stays at 200 steps. DDPM walks all 1000 integer steps.
- The RMS between the `mean()` and `sample()` 112 caches is 0.00035. Most submitted weights used `sample()`.
- Dropping the two Part 1 VAEs moved the official mark from 22.8 on `25183e68` to 23.0 on `32d03489`.

## Do not

- Do not train again, and do not submit 512 again. The flat 512 local best is 0.3005, and `fc8581c` failed during generation on the grader. The stride-2 round is the current generator, best official score 23.0 on `32d03489`. Do not change v-prediction, attention, or 512 at the same time.
- Do not change width, attention, downsampling, or the time distribution again on the 112 flow.
- Do not port last year's Hotdog-Generator notebook, and do not copy its UNet or its "keep the image with the highest classifier probability" loop. Selecting or optimising images against the public classifier scores 0 on Part 2 D2.
- Do not train for 150k steps. In the specification, 150k was worse than 60k: cleaner images, farther from the data, and a worse CMMD.
- Do not embed dataset images in the submission, and do not bypass generation. Pretrained weights are explicitly allowed only for a frozen autoencoder. Do not submit a whole SD or FLUX generator from Hugging Face.
- Do not leave a commit marked when the card and `generate.py` disagree. The card in `6d483a9` still described 224, so the commit that records the 20.4 model card has to be marked even though it redraws Part 3. Do not push a handoff-only commit that might then be marked.
- Do not add `_data/*.pt` or a pile of old EMAs back into a scored commit.
- Do not train inside `generate.py`. The grader has no `--ckpt` argument. The default path must be the EMA being submitted.
- Part 1: Bernoulli on MNIST; Gaussian, 28x28, tanh, and pixels in [-1, 1] on hot dogs; anneal the KL. Fewer than 1 million parameters. `figures/README.md` says P5, which is wrong. The specification and the preview say P6. Do not "fix" that unless the user asks.
