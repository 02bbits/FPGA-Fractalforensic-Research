# FPGA Watermark Research

Software reference implementation of **FractalForensics** (proactive deepfake
detection and localization with semi-fragile fractal watermarks, ACM MM 2025;
paper in `doc/FractalForensic.pdf`), built as the baseline for an FPGA
accelerator. It contains the watermark generator, the embedding/recovery
network (loads the authors' released checkpoints unchanged), benign and
deepfake attacks, the CelebA-HQ evaluation that reproduces the paper's tables,
and tools for hardware work (per-stage timing, golden-reference block dumps).

This README documents the **code**. For the paper's method, see the PDF;
`pseudocode.md` maps each stage to paper sections.

---

## Contents

1. [Quick start](#1-quick-start)
2. [Repository layout](#2-repository-layout)
3. [How the system works](#3-how-the-system-works)
4. [Conventions](#4-conventions)
5. [`core/` — watermark, network, metrics](#5-core--watermark-network-metrics)
6. [`attacks/` — benign and deepfake manipulations](#6-attacks--benign-and-deepfake-manipulations)
7. [`scripts/` — runnable entry points](#7-scripts--runnable-entry-points)
8. [`models/` — third-party deepfake generators](#8-models--third-party-deepfake-generators)
9. [Data, weights, results](#9-data-weights-results)
10. [Reproduction results vs. the paper](#10-reproduction-results-vs-the-paper)
11. [Performance and FPGA notes](#11-performance-and-fpga-notes)
12. [Known issues and limitations](#12-known-issues-and-limitations)
13. [Future improvements](#13-future-improvements)

---

## 1. Quick start

```bash
pip install -r requirements.txt          # torch, torchvision, numpy, pillow, opencv, kornia, lpips

python3 scripts/watermark_demo.py                        # self-check of the watermark generator
python3 scripts/encode.py --image images/tony.jpg        # embed -> results/watermarked_512.png
python3 scripts/decode.py                                # recover + score it
python3 scripts/pipeline.py --image images/tony.jpg      # embed -> benign attacks -> scores + overlay
python3 scripts/benchmark.py --size 256                  # per-stage latency
```

Run every script **from the project root** (paths such as `weights/512` and
`results/` are relative). Plain `python3` (3.14 here) runs everything in
`core/`, `attacks/` and `scripts/`; each deepfake model in `models/` has its own
isolated environment (section 8).

---

## 2. Repository layout

```
.
├── README.md             this file
├── AGENTS.md             short operating notes for coding agents (commands, conventions)
├── STRUCTURE.md          older one-screen project tree
├── pseudocode.md         pipeline pseudocode keyed to paper sections
├── requirements.txt
├── core/                 the method itself (no I/O, no CLI)
│   ├── watermark.py      fractal watermark generation (Hilbert curve + chaotic encryption)
│   ├── blocks.py         ConvBlock, SEBlock, SEResBlock
│   ├── network.py        encoder (FractalForensics), decoder, checkpoint loading
│   ├── discriminator.py  training-only discriminator
│   ├── pipeline.py       FractalForensicsPipeline: one object wrapping all of the above
│   ├── metrics.py        bit / patch accuracy, per-patch error map
│   └── losses.py         training losses (no training loop is shipped)
├── attacks/
│   ├── manipulations.py  benign ops: Identity, Resize, GaussianNoise, GaussianBlur, MedianBlur, Jpeg
│   └── deepfakes.py      wrappers that run deepfake models in their own venvs
├── scripts/              CLI entry points (section 7)
├── models/               third-party deepfake repos + weights (~24 GB), our download/ and runners/
├── weights/{256,512}/    FractalForensics encoder.pth / decoder.pth (official release)
├── data/                 CelebA-HQ (CelebAMask-HQ release), see data/README.md
├── images/               sample photos (tony.jpg, deepfaked-tony.jpg)
├── results/              all script outputs
└── doc/                  reference papers (PDF)
```

---

## 3. How the system works

```
                 parameters r, m, o, x0, a, k, d, n
                                 │
                 core/watermark.generate_watermark          (CPU, < 1 ms)
                                 │
              w : (1, 4, 2^n, 2^n) bits, one 4-bit entry per image patch
                                 │
 image I ──────────► encoder (core/network.FractalForensics) ──► I_wm   (watermarked, PSNR ≈ 34–38 dB)
 (1,3,H,W) in [-1,1]                                                │
                                         benign op or deepfake ─────┤
                                                                    ▼
                                    decoder (core/network.WatermarkDecoder)
                                                                    │
                                     w_rec : (1, 4, 2^n, 2^n) bit probabilities
                                                                    │
                                core/metrics: compare w_rec with regenerated w
                                   ├─ patch accuracy  → real / fake decision
                                   └─ per-patch error → localization overlay
```

**Entry-to-patch.** The image is treated as a `2^n × 2^n` grid of 32×32 patches
(256px → 8×8 grid, 512px → 16×16). Each watermark entry is embedded into its own
patch, so a lost entry tells you *where* the image was edited.

**Semi-fragile.** The network was trained so that benign processing (JPEG,
noise, blur, resize) keeps the entries intact, while deepfake generators, which
re-synthesize pixels, destroy them. Detection compares the fraction of intact
patches (*patch accuracy*): real ≈ 0.97–1.0, deepfaked ≈ 0.1–0.45.

**Nothing to store.** The ground-truth watermark is never saved. The verifier
regenerates it from the same parameters, which act as the secret key.

---

## 4. Conventions

| Thing | Convention |
|---|---|
| Image tensors | `float32 (B, 3, H, W)` in **[-1, 1]**, RGB |
| Watermark tensors | `float32 (B, 4, w, w)` of 0/1, **channel 0 = MSB** (bit 3) |
| Recovered watermark | same shape, sigmoid probabilities; thresholded at 0.5 |
| Curve points | `(x, y)` tuples, x = column, y = row, origin top-left |
| Resolutions | 256px: `wtm_size=8`, `latent_channels=64`, `n=3`; 512px: `wtm_size=16`, `latent_channels=128`, `n=4` |
| Patch size | always `img_size / wtm_size = 32` px |
| Devices | every script takes `--device`, default `cuda` when available |
| Working directory | project root (relative paths everywhere) |

---

## 5. `core/` — watermark, network, metrics

### `core/watermark.py` — fractal watermark generation (paper §3.2)

`generate_watermark(r, m, o, x0, a, k, d, n) -> torch.Tensor (1, 4, 2^n, 2^n)`

| Step | Function | Parameter (range) |
|---|---|---|
| 1. Hilbert curve over the `2^n × 2^n` grid | `hilbert_curve(n)` (d2xy walk) | `n`: 3 for 256px, 4 for 512px |
| 2. Rotate the path | `apply_rotation(curve, r)` | `r` ∈ 0..3 (×90°) |
| 3. Mirror the path | `apply_mirroring(curve, m)` | `m` ∈ 0..8, applied as `m % 8` (D4 group: identity, flip-x, flip-y, flip-both, transpose, 3 transpose+flip) |
| 4. Change visit order | `apply_order_modification(curve, o)` | `o`: 0 none, 1 reverse, 2 zigzag, 3 cross-flip |
| 5. Chaotic encryption | logistic map `x ← a·x·(1−x)` | `x0` ∈ [0.1, 0.9], `a` ∈ [3.7, 4.0), burn-in `k` ∈ [100, 1000] |
| 6. Digit extraction | `extract_dth_digit(x, d)` | `d` ∈ [2, 20]; **unreliable above ~15** (float64 precision) |
| 7. Fill the matrix along the curve | `w[y, x] = digit` | each entry is a decimal digit 0–9 |
| 8. To bits | `to_4bit_binary_tensor` (LSB-first), then channel flip → MSB-first | |

Transforms move along the *visit order*, not the positions, so every variant
still covers the full grid. Entries are digits 0–9, so 4-bit values 10–15 never
occur; the official test watermarks have the same distribution. Helper
functions `mirror_route` and `shift_start` are kept from the merged route tools
but are not used by `generate_watermark`.

### `core/blocks.py` — building blocks

| Class | Structure | Parameters (`state_dict` keys) |
|---|---|---|
| `ConvBlock(in, out, kernel_size=3, stride=1, padding=1, activation=True)` | Conv2d (no bias) → BatchNorm2d → LeakyReLU(0.01, inplace) | `conv.weight`, `bn.{weight,bias,running_mean,running_var}` |
| `SEBlock(channels, reduction=16)` | global avg-pool → Linear(C→C/16) → ReLU → Linear(C/16→C) → sigmoid → scale input | `fc.0.weight`, `fc.2.weight` |
| `SEResBlock(channels)` | `LeakyReLU(SE(ConvBlock(x)) + x)` | `conv.*`, `se.fc.*` |

Call `.eval()` before testing: in training mode BatchNorm ignores the running
statistics. `scripts/dump_block.py` exercises these blocks with custom or
pretrained weights.

### `core/network.py` — encoder and decoder (paper §3.3, Fig. 2)

Parameter names mirror the official implementation, so the released
checkpoints load with `load_state_dict` unchanged.

**Encoder `FractalForensics(img_size, wtm_size, latent_channels, img_blocks, wtm_blocks, rec_blocks)`**, with `C = latent_channels`:

| Module | Layers | Output (256px / 512px) |
|---|---|---|
| `image_extractor` (`ImageFeatureExtractor`) | ConvBlock 7×7 3→C, then `img_blocks` × SEResBlock(C) | C×H×W, full resolution |
| `watermark_diffuser` (`WatermarkDiffusion`) | nearest upsample ×32 (entry → patch), ConvBlock 4→32, `wtm_blocks` × SEResBlock(32), ConvBlock 32→C | C×H×W |
| `fusion` | concat → ConvBlock 2C→1.5C → ConvBlock 1.5C→C | C×H×W |
| `resblocks` | `rec_blocks` × SEResBlock(C) | C×H×W |
| `recon` | concat with input image → ConvBlock (C+3)→32 → ConvBlock 32→3 (no activation) → clamp [-1, 1] | 3×H×W |

Every encoder layer runs at **full image resolution**, which is why embedding
dominates runtime (section 11).

**Decoder `WatermarkDecoder(latent_channels, num_blocks)`**: ConvBlock 5×5
3→C/2, Dropout2d, ConvBlock C/2→C stride 2, Dropout2d, ConvBlock C→C stride 2,
`num_blocks` × SEResBlock(C), then three stride-2 ConvBlocks (C→C, C→C/2,
C/2→C/2, with dropout), a 1×1 conv to 4 channels and a sigmoid. Five stride-2
stages: H/32 = one output per 32px patch.

**Checkpoint helpers**

- `infer_block_counts(encoder_state, decoder_state)` reads the block counts from
  the weights themselves.
- `load_encoder_decoder(weights_dir, img_size, wtm_size, latent_channels, device)`
  builds both networks, loads `encoder.pth` and `decoder.pth`, and puts them in
  eval mode.

Block counts in the released checkpoints:

| | img | wtm (diffusion) | rec | dec |
|---|---|---|---|---|
| 256px | 5 | **8** | 4 | 3 |
| 512px | 6 | **16** | 5 | 4 |

The diffusion counts equal `wtm_size`. The official tester sets
`wtm_blocks = wtm_size`, which looks like a typo for `wtm_blocks`, and the
weights were trained that way. Always load through `from_weights` /
`load_encoder_decoder` rather than the paper's numbers.

### `core/discriminator.py` — `Discriminator(latent_channels=64, num_blocks=3)`

ConvBlock 3→C stride 2 → `num_blocks` × SEResBlock(C) → avg-pool → Dropout(0.3)
→ Linear(C→1) logit. It is used only for adversarial training (`L_adv`, `L_D`).
**No weights were released**, so it is randomly initialized and its outputs
carry no meaning; scripts print them for inspection only.

### `core/pipeline.py` — `FractalForensicsPipeline`

One object for one resolution:

```python
from core import FractalForensicsPipeline
p = FractalForensicsPipeline.from_weights('weights/512', img_size=512, wtm_size=16,
                                          latent_channels=128, device='cuda')
w      = p.generate_watermark(r=1, m=2, o=3, x0=0.5, a=3.9, k=100, d=3, n=4)  # (1,4,16,16) on device
img_wm = p.embed(img, w)          # (B,3,512,512) -> watermarked
w_rec  = p.decode(img_wm)         # (B,4,16,16) probabilities
logit  = p.discriminate(img_wm)   # (B,1), untrained
```

- `generate_watermark` raises if `n` does not match the pipeline's `wtm_size`.
- `embed`, `decode` and `discriminate` validate the image shape and size.
- `eval()` / `train()` switch all three submodules.
- `from_weights` infers block counts from the checkpoint; the discriminator stays random.

Gradients are not disabled inside the pipeline; wrap calls in `torch.no_grad()`.

### `core/metrics.py` — scoring

| Function | Returns |
|---|---|
| `bit_accuracy(w_gt, w_rec)` | fraction of matching bits (batch mean) |
| `patch_accuracy(w_gt, w_rec)` | **official metric**: fraction of entries whose 4 bits all match |
| `patch_accuracy_per_image(w_gt, w_rec)` | numpy `(B,)`, the per-image score used for AUC |
| `patch_error_map(w_gt, w_rec)` | bool `(B, w, w)`, True where an entry was lost (localization) |

### `core/losses.py` — training objectives (paper §3.4)

`mse_loss`, `lpips_loss`, `decoder_loss` (L1), `discriminator_loss`,
`adversarial_loss`, `total_loss` (weighted sum, default weights
`{'mse': 1, 'lpips': 0.5, 'adv': 0.01, 'dec': 12}` from §4.1), and
`build_lpips(device)`. No training loop exists in the repo; these are the parts
one would need.

---

## 6. `attacks/` — benign and deepfake manipulations

### `attacks/manipulations.py` — benign operations (paper Table 2)

Callables on `(B,3,H,W)` tensors in [-1, 1]. `ATTACKS` maps the official
configuration strings to instances; `get_attack(name)` looks one up.

| Key | Class | What it does |
|---|---|---|
| `Identity()` | `Identity` | no-op |
| `Resize(0.5)` | `Resize(ratio)` | nearest downscale, then bilinear (antialiased) back up, as in the official harness |
| `GaussianNoise()` | `GaussianNoise(std=0.1)` | additive white noise |
| `GaussianBlur(2,3)` | `GaussianBlur(sigma=2, kernel=3)` | torchvision Gaussian blur |
| `MedBlur(3)` | `MedianBlur(kernel=3)` | 3×3 median via `unfold`, replicate padding |
| `Jpeg(50)` | `Jpeg(quality=50)` | **real** PIL JPEG round trip (4:2:0 chroma); the official code uses a differentiable JPEG simulation, so this one is harsher |

### `attacks/deepfakes.py` — deepfake models as black boxes

```python
from attacks.deepfakes import get_deepfake
attack = get_deepfake('SimSwap')          # SimSwap, StarGAN, UniFace, E4S, DiffSwap, StyleMask, HyperReenact
attack.available()                        # repo + runner + venv present?
fakes = attack.run(targets, sources)      # (B,3,H,W) in [-1,1] -> same shape
```

`targets` are the images to manipulate (the watermarked ones); `sources`
provide the identity or pose. `run()` writes each pair to a temp directory as
PNG (uint8, the way a real image would travel), calls
`models/<Repo>/.venv/bin/python models/runners/<name>_runner.py --pairs SRC,TGT ... --output-dir OUT`
with `cwd=models/<Repo>`, and loads the results back. Each model's incompatible
old dependencies stay inside its own venv. Timeout: 1200 s per call.

---

## 7. `scripts/` — runnable entry points

All scripts insert the project root into `sys.path`, so they run as
`python3 scripts/<name>.py`. The 512px scripts share constants and helpers from
`encode.py`.

### Single-image tools (512px)

| Script | Purpose | Key options | Outputs |
|---|---|---|---|
| `encode.py` | center-crop the largest square (≤512px, resized to 512), generate + embed, paste back without stretching | `--image`, `--out`, `--box-out`, watermark knobs `--r --m --o --x0 --a --k --d` | `results/watermarked_512.png`, `results/watermark_box.json`, PSNR |
| `decode.py` | re-crop with the saved box (center crop if none), recover, score against the regenerated watermark | `--image`, `--box`, `--out`, same knobs | `results/recovered_watermark.npy`, bit/patch accuracy |
| `pipeline.py` | automatic flow: (face or center) crop → embed → all benign attacks → scores → simulated 128px tamper → overlay | `--image`, `--face`, knobs | accuracy table, `results/localization_512.png` |
| `localize.py` | red overlay where a **deepfake of the watermarked image** lost the watermark; rescales the box if the deepfake changed resolution | `--image` (required), `--box`, `--out`, knobs | `results/localization_deepfake.png` |
| `face_pipeline.py` | Haar face detection (largest face ×1.3, square) → embed → paste back → recover from the pasted image; prints (untrained) discriminator logits | `--image` (default: `IMAGE_PATH` at the top of the file), `--stage both\|encode\|decode` | `results/face_watermarked_{full,crop}.png`, `results/face_box.json` |

The watermark knobs default to `WM_DEFAULTS = dict(r=1, m=2, o=3, x0=0.5,
a=3.9, k=100, d=3)` in `encode.py`. **Decoding must use the same knobs as
encoding**, because they are the key.

### Evaluation and hardware tools

| Script | Purpose | Key options | Outputs |
|---|---|---|---|
| `watermark_demo.py` | assert-based self-check of `generate_watermark` (shape, binary values, key sensitivity) | none | prints OK |
| `evaluate.py` | 256px quick evaluation on one image (synthetic noise by default): all benign ops + simulated tamper | `--image`, `--weights` (default `weights/256`) | table, `results/localization.png` |
| `eval_celeba.py` | **paper reproduction** on the official CelebA-HQ test split (details below) | `--size 256\|512`, `--n` (0 = all 2824), `--batch`, `--deepfakes`, `--seed`, `--data` | `results/celeba_<size>.json`, `results/celeba_<size>_<model>_{cumulative,sample}.png` |
| `benchmark.py` | per-stage latency: create watermark / embed / decode / discriminate, with CUDA sync and warm-up | `--size`, `--batch`, `--iters`, `--warmup`, `--device` | table: params, median/mean/std/min ms, ms per image |
| `dump_block.py` | golden reference for one `ConvBlock` / `SEResBlock`: raw params, BatchNorm folded into conv weight/bias, input and output as `.npy`; asserts that the folded conv reproduces the block | `--block conv\|seres`, `--in`, `--out`, `--kernel`, `--stride`, `--padding`, `--no-act`, `--hw H W`, `--weights` + `--prefix`, `--state` (custom state_dict `.pt`), `--input` (custom `.npy`), `--outdir` | `results/block_dump/*.npy` (float32, C order) |

**`eval_celeba.py` protocol** (mirrors the official `test.py` / `tester.py`):

1. Test files: CelebA-HQ images whose source CelebA file is in the CelebA test
   partition (`182638.jpg`..`202599.jpg`), from `CelebA-HQ-to-CelebA-mapping.txt`
   (2824 images).
2. Each 1024px image is resized to the model size (bilinear).
3. A random watermark is drawn per image from the paper's parameter ranges
   (`d` capped at 15), seeded.
4. Embed. Visual quality: PSNR, SSIM (kornia, window 5), LPIPS (AlexNet).
5. All six benign ops, then decode: bit and patch accuracy.
6. Deepfakes on the uint8-quantized watermarked images, with `source = clean
   image of the previous index` (`torch.roll(…, 1)`), sent in chunks of 100 per
   runner call.
7. AUC: real = per-image patch scores over all benign ops, fake = per-image
   deepfake scores (Mann–Whitney, ties count half).
8. Cumulative localization: lost entries per patch position summed over the
   set, normalized (paper Fig. 4, row 3).

On a 4 GB GPU use `--batch 1` at 512px and `--batch 2` at 256px. The CUDA cache
is freed before the deepfake subprocesses start.

---

## 8. `models/` — third-party deepfake generators

```
models/
├── <Repo>/          upstream clone (+ .venv/ when set up) — never edit these
├── download/        <model>.sh weight download scripts (re-runnable, wget -c)
├── runners/         <model>_runner.py CLI adapters + _common.py helpers
└── README.md        per-model setup status
```

Runner contract: `--pairs SRC,TGT [...] --output-dir DIR`; write
`DIR/<target-stem>.png` at the target's resolution. `_common.py` provides
`parse_args`, `load_rgb`, `save_rgb`, `target_size`, `output_path`.

| Model | Kind | Status | Runner notes |
|---|---|---|---|
| SimSwap | face swap | **verified** | uses the 512px beta generator (`checkpoints/512/550000_net_G.pth`, like the official eval), falls back to 224px; ArcFace identity from the source |
| StarGAN v2 | reenactment | **verified** | CelebA-HQ EMA checkpoint at 256px; target structure + source style, domain 0 |
| UniFace | face swap | unverified | needs custom CUDA ops, >4 GB VRAM |
| E4S | face swap | unverified | facevid2vid checkpoint is a manual download; delegates to the repo script |
| DiffSwap | face swap | unverified | dlib/TF/Lightning stack; delegates to `pipeline.py` |
| StyleMask | reenactment | unverified | pytorch3d/DECA, 1024px |
| HyperReenact | reenactment | unverified | DECA, 1024px |
| InfoSwap | face swap | not available | weights only by email from the authors |

Only SimSwap and StarGAN have venvs (setup commands in `models/README.md`).

---

## 9. Data, weights, results

- **`weights/256`, `weights/512`**: `encoder.pth` + `decoder.pth` from the
  official release (byte-identical). `encode.py:resolve_weights()` prefers
  these.
- **`data/`**: `raw/CelebAMask-HQ.zip` (official release, 3.15 GB) and
  `CelebAMask-HQ/` with the mapping file and the extracted test images. Setup
  is in `data/README.md`. The license is non-commercial research only; do not
  redistribute.
- **`images/`**: `tony.jpg` and `deepfaked-tony.jpg`, a deepfake of the
  watermarked image for `localize.py`.
- **`results/`**: everything the scripts write: JSON reports and logs,
  overlays, `.npy` dumps. Safe to delete; the scripts recreate it.
- **`doc/`**: reference papers.

---

## 10. Reproduction results vs. the paper

`eval_celeba.py`, 500 images of the official CelebA-HQ test split, GTX 1650
(full numbers in `results/celeba_{256,512}.json`).

| Metric | Ours 256 | Paper 256 | Ours 512 | Paper 512 |
|---|---|---|---|---|
| PSNR / SSIM / LPIPS | 34.39 / 0.974 / 0.017 | 35.93 / 0.974 / 0.013 | 38.17 / 0.980 / 0.014 | 38.13 / 0.981 / 0.014 |
| Benign patch accuracy (average of 6 ops) | 98.73% | 99.55% | 99.64% | 99.73% |
| SimSwap patch accuracy | 44.7% | 78.19% | 22.2% | 60.79% |
| StarGAN patch accuracy | 13.4% | 9.92% | 12.3% | 10.02% |
| Detection AUC (SimSwap, StarGAN) | 1.00 / 1.00 | 99.99% | 1.00 / 1.00 | 99.99% |

- **512px matches the paper closely.** 256px is slightly lower on benign ops,
  partly because our JPEG is real JPEG rather than the official simulation.
- **SimSwap:** watermark loss is concentrated on the face, as in the paper's
  Fig. 4, but the 512px generator also loses more of the background than the
  paper reports. A resize round trip without the generator keeps 99.97% of
  entries, so the loss comes from the generator itself. Lower recovery on fakes
  only makes detection easier.
- **Not reproduced:** 6 of the 8 deepfake models in Table 3 (they need more
  than 4 GB VRAM or private weights), the LFW cross-dataset tables, and the
  cropping experiment.

---

## 11. Performance and FPGA notes

`scripts/benchmark.py`, batch 1, median ms per image:

| Stage | 256px GTX 1650 | 512px GTX 1650 | 256px CPU |
|---|---|---|---|
| Create watermark | 0.21 | 0.43 | 0.16 |
| Embed | **63.9** | **765** | **467** |
| Decode | 2.6 | 26.4 | 13.7 |
| Discriminate | 3.6 | 34.3 | 20.3 |

Compute per image (multiply-accumulates in Conv/Linear layers):

| Module | 256px | 512px |
|---|---|---|
| encoder: image_extractor | 12.7 G | 236.9 G |
| encoder: watermark_diffuser | 6.1 G | 48.6 G |
| encoder: fusion | 10.9 G | 174.0 G |
| encoder: resblocks | 9.7 G | 193.3 G |
| encoder: recon | 1.3 G | 10.1 G |
| **encoder total** | **40.7 G** | **662.8 G** |
| decoder | 1.1 G | 18.9 G |
| discriminator | 1.8 G | 29.2 G |

Implications for the accelerator:

- **Embedding is the target.** It accounts for about 90% of runtime and is made
  almost entirely of 3×3 convolutions at full resolution, inside `SEResBlock`s.
- **Fold BatchNorm into the conv** for inference: `w' = w·γ/√(var+ε)`,
  `b' = β − mean·γ/√(var+ε)`. `dump_block.py` exports exactly this and checks
  it against PyTorch.
- **The SE block needs a global average over the whole feature map** before
  channels can be rescaled. That is a full-frame dependency inside every
  residual block, which matters for streaming or tiled designs.
- **Generation and decoding are cheap.** Watermark generation is scalar CPU
  work; the decoder is about 35× cheaper than the encoder.

---

## 12. Known issues and limitations

- The discriminator has no released weights; its outputs are not meaningful.
- `extract_dth_digit` loses precision for `d > ~15` (float64), so evaluation
  caps `d` at 15.
- `encode.py:resolve_weights()` and `AGENTS.md` still mention the
  `FractalForensics/` vendored repo and `FractalForensics/ANALYSIS.md`, which
  are no longer in the tree. The official code is at
  github.com/wangty1/fractalforensics.
- `pseudocode.md` lists `latent = 64` and the paper's block counts; the 512px
  model uses 128 channels, and the checkpoints use the counts in section 5.
- No training loop: `core/losses.py` and `core/discriminator.py` are
  components only.
- The deepfake wrappers reload the model on every `run()` call;
  `eval_celeba.py` batches 100 pairs per call to amortize this.

---

## 13. Future improvements

These come from security and key-space checks run against the released
256px checkpoint on the CelebA-HQ test split. They are not yet fixed in code.

### 13.1 The key space is smaller than the paper's 144 shapes suggest

All 4 × 9 × 4 = 144 `(r, m, o)` triples produce only **16 distinct curves**, at
both 8×8 and 16×16:

- Rotations are members of the square's 8-element symmetry group, so rotation
  × mirroring gives 8 curves, not 36. `m = 8` wraps to `m = 0` (`m % 8`).
- Reverse doubles that to 16.
- Cross-flip (a transpose) and zigzag only reproduce curves that already exist.

Key space with the encryption parameters:

| Parameter | Range | Distinct values |
|---|---|---|
| shape `(r, m, o)` | 144 triples | 16 curves |
| `x0` | [0.1, 0.9] | 1.44 × 10¹⁶ float64 values |
| `a` | [3.7, 4.0) | 6.76 × 10¹⁴ float64 values, about 11% weak (13.2) |
| `k` | 100–1000 | 901 |
| `d` | 2–20 | 19 nominal, 14 usable (2–15) |

Nominal (paper) ≈ 2.4 × 10³⁷; effective ≈ 1.7 × 10³⁶ (about 2¹²⁰). Brute force
stays infeasible, so the loss is cosmetic, but the shape parameters add only 4
bits. **Improvement:** document 16 shapes, or add variations that are not
symmetries of the square, such as other space-filling curves or `shift_start`
offsets (`shift_start` already exists in `core/watermark.py`, unused).

### 13.2 Weak keys: periodic logistic-map windows

About 11% of `a` values in [3.7, 4.0) fall in periodic windows of the
logistic map (the largest is around 3.83). There the sequence settles into a
short cycle and the watermark digits repeat, giving a low-entropy watermark.
**Improvement:** in `generate_watermark`, reject `a` values whose digit stream
is periodic (or whose Lyapunov exponent is ≤ 0), and validate the ranges.

### 13.3 Cap `d` at 15

`extract_dth_digit` reads the d-th decimal digit of a float64, which has about
15–16 significant digits, so `d > 15` returns noise or zeros. `eval_celeba.py`
caps it; `generate_watermark` still accepts up to 20. **Improvement:** raise on
`d > 15`, or switch to exact arithmetic.

### 13.4 Watermarks can be copied without the key

The encoder and decoder weights are public, and decoding needs no key, so
anyone can read the bits off a protected image and embed them into another.

| Test (20 pairs, 256px) | Patch accuracy under the owner's key |
|---|---|
| Decode watermarked A (no key) → embed those bits into a different face B | **0.996**, accepted as genuine |

The same move defeats detection: deepfake a protected image, then re-embed the
bits read from the original, and it passes as real. The paper's threat model
(a black-box deepfake by an attacker unaware of the watermark) excludes this;
the key prevents forging from nothing but not copying. **Improvements:**

- a **secret network**: per-owner fine-tuned or keyed encoder/decoder weights,
  so third parties cannot decode or re-embed;
- **binding the watermark to the content**: derive the entries from a key plus
  a robust hash of each patch, or sign the image, so a transplanted watermark
  no longer matches the image it sits on;
- an **adaptive-attacker evaluation**: add decode-and-re-embed as an attack in
  `eval_celeba.py` so the evaluation reports it.

### 13.5 "Never watermarked" looks the same as "fully faked"

Decoding needs the reference watermark, which is regenerated from the 7
parameters. Without it the decoder output means nothing:

| Case (100 images, 256px) | Patch accuracy |
|---|---|
| watermarked, right key | 1.000 |
| never watermarked | 0.100 (range 0.03–0.20) |
| watermarked, wrong key | 0.107 |

About 10% is chance level (10 possible digits per entry), and it is also what
reenactment deepfakes score (StarGAN 12–13%). A score near 10% therefore cannot
tell "fully re-synthesized" from "never protected with this key". The decoder
is nearly as confident on clean images (mean `|p − 0.5|` 0.459) as on
watermarked ones (0.500), so its output gives no "is anything here?" signal.
**Improvements:**

- train a presence detector, or release and train the discriminator
  (`core/discriminator.py`), to separate "watermarked then destroyed" from
  "never watermarked";
- the paper's suggestion: a key-free self-check that uses the fractal's
  structure. The chaotic digits currently hide that structure, so it would need
  a structured, unencrypted component in the watermark.

### 13.6 Key management

`encode.py` and `decode.py` share one fixed key (`WM_DEFAULTS`).
`eval_celeba.py` draws per-image keys but keeps them only in memory.
**Improvement:** store the 7 parameters per image or per owner (a small
JSON or database record next to `watermark_box.json`) and look them up at
verification time.

