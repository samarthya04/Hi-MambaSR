# Efficient Identity-Anchored Face Super-Resolution — Project Context

> **Living document.** This is the single source of truth for the project.
> Update it after every new finding, decision, or code change (see
> [Update Protocol](#update-protocol) at the bottom). Keep it consistent with
> the current approach — remove or clearly mark anything we've moved away from.

- **Document version:** v0.2
- **Last updated:** 2026-07-16
- **Owner:** (project lead)
- **Audience:** teammates / collaborators

---

## 1. One-line thesis

> A **distillation-based, identity-anchored face super-resolution** method that
> transfers the realism of a heavy diffusion teacher (**DiffBIR v2.1**) into a
> **lightweight student trainable end-to-end on 6 GB of VRAM**, characterized
> along the **quality-versus-training-budget frontier** on consumer hardware.

The constraint (consumer 6 GB training) is the scientific question, not a
limitation to apologize for. We do **not** headline "beat SOTA."

---

## 2. Goal and scope (be honest about this)

- **Primary goal:** a rigorous, publishable paper.
- **Venue realism:** A strong conference (CVPR/ICCV/ECCV) or a solid journal
  (IEEE TIP / TCSVT / TMM), or a challenge track (NTIRE/AIM). **TPAMI is a
  far-horizon stretch, not the target** — it rewards sweeping, theory-heavy
  contributions, which this systems/empirical study is not.
- **What makes reviewers *satisfied* (our actual optimization target):**
  rigor, honest scoping, fair equal-compute baselines, ablations, and
  reproducibility — **not** distance from prior work. Being far from all prior
  work is a *risk* (no baselines, nothing to calibrate against), not safety.

### Contribution claims we must be able to defend
1. **Efficiency / trainability:** student reaches most of the teacher's
   perceptual quality at a fraction of the *training* cost, trainable on 6 GB.
2. **Identity fidelity:** outputs preserve subject identity better than a naive
   distilled student, measured by a face-recognition embedding.
3. **Frontier characterization:** a *curve* (quality vs training budget —
   VRAM, GPU-hours, params, data), not a single number.

---

## 3. History — what was tried before, and why it struggled

Two earlier codebases exist (uploaded as zips). Both are being **superseded**
by the current approach, but their infrastructure is being **reused**.

### 3.1 VisionWeaver (reimplementation of *SupResDiffGAN*)
- A diffusion-GAN SR reimplementation.
- Status: prior experience; not the base for the new pipeline.

### 3.2 Hi-MambaSR (Mamba2 + Swin latent diffusion-GAN)
- Custom **Mamba2 + Swin U-Net** denoiser inside a latent framework, plus a
  dual-path relativistic PatchGAN discriminator.
- **Symptoms reported:** training is very slow; even after days/weeks the
  outputs are far from appealing; metrics unsatisfying.

### 3.3 Root-cause diagnosis of Hi-MambaSR (confirmed by code review)
- **No pretrained generative prior.** The VAE is a frozen pretrained
  autoencoder (good), **but the denoiser/U-Net is trained from scratch.** The
  only pretrained weights in the repo are the ResNet-50 in the discriminator.
  A from-scratch generator on 6 GB cannot learn the full distribution of
  realistic faces → **hard, low realism ceiling that more training won't move.**
  *This is the primary reason results look bad.*
- **Not really a diffusion model.** The generator predicts the clean latent in
  one shot (`x_gen_0 = generator(lr_lat, x_t, t)` with a Charbonnier loss to the
  GT latent); EMA validation even feeds zeros for the noised latent. It behaves
  as a **regression net + GAN**, which trends toward smooth/unconvincing detail.
- **Over-stacked, conflicting losses.** ~8 simultaneous terms (Charbonnier,
  FFT mag+phase, regional LPIPS×5, VGG, Sobel edge, color L1, latent L1,
  relativistic GAN, InfoNCE) under a 4-phase curriculum. Several pull toward
  pixel-averaged blur, fighting the realism objective.
- **Speed sink:** the pipeline **decodes the latent to full 256px every step**,
  then runs LPIPS×5 + VGG + discriminator at full res. Latent diffusion is
  supposed to stay in latent space during training.
- **Wrong data for the goal:** trained on **DIV2K** (general natural images),
  bicubic degradation — not faces, not blind/real-world degradation.
- **No identity objective** — critical omission for faces.

### 3.4 What we KEEP from Hi-MambaSR (genuinely good infra)
Frozen VAE with slicing/tiling · bf16 mixed precision · 8-bit AdamW ·
gradient accumulation (effective batch ~24) · EMA with CPU offload ·
micro-batch decoding · R1 penalty · relativistic GAN option · resumable
dataloader · fault-tolerant logging. The **Mamba2/Swin backbone is reused as
the student**, not discarded.

---

## 4. Current approach (the plan we are executing)

**Offline knowledge distillation** from a frozen heavy teacher into a light
student, all student training on a single 6 GB laptop.

### 4.1 Pipeline shape
1. **Data:** CelebA-HQ, working at **512×512 HR, ×4** (so **128×128 LR**).
2. **Degradation:** **Real-ESRGAN-style blind degradation** (regime A: noise,
   blur, JPEG). Use a **fixed, documented degradation set** (reproducible;
   fair across methods) rather than on-the-fly random degradation.
3. **Teacher (offline, one-time):** run **DiffBIR v2.1** over the degraded LR
   inputs and **cache its outputs to disk** (plus, cheaply, final latents).
   The teacher **never** runs during student training and never trains.
4. **Student (all iteration here):** the reused **Mamba2/Swin** model learns to
   match the cached teacher targets. Trains on 6 GB.
5. **Identity anchoring:** add a **face-recognition identity loss**
   (ArcFace/AdaFace embedding cosine between decoded output and input) from
   day one.
6. **Losses (simplified vs old repo):** distillation/reconstruction in latent
   space + identity + light *periodic* LPIPS (decode occasionally, not every
   step). Drop FFT/edge/color/contrastive; GAN only if clearly needed, late.

### 4.2 Teacher: DiffBIR v2.1 (committed 2026-07-16)
- Two-stage: SwinIR degradation removal → **IRControlNet on frozen Stable
  Diffusion 2.1** for texture synthesis. Used as a face-restoration backbone in
  the NTIRE 2026 challenge.
- **Why it fits us:** it's a *heavy, multi-step* teacher, so "compress an
  expensive teacher into a 6 GB-trainable student" is a clean, defensible
  distillation story (sidesteps "why not just use the one-step SOTA").
- **Feasibility on 6 GB:** SD 2.1 @ 512 runs inference on ~4 GB; DiffBIR ships
  **low-VRAM tiled sampling** (tiled stage-1, VAE encode/decode, diffusion).
- **VAE compatibility (confirmed 2026-07-16):** our student's VAE
  (`stabilityai/sd-vae-ft-mse`, from `model_config.get_vae`) is the same
  SD-family autoencoder as DiffBIR's SD 2.1. **Teacher latents and student
  latent space are compatible out of the box** — no VAE bridge needed.
- **Repo:** `github.com/XPixelGroup/DiffBIR` (Apache-2.0). Install: conda
  py3.10 + `pip install -r requirements.txt` (their default is torch 2.2.2).
  **Weights auto-download** on first inference; face weights = `v1_face.pth`
  (FFHQ) + IRControlNet `v2.1`.
- **Low-VRAM must-dos:** use **`--captioner none`** (the default `llava`
  captioner will not co-fit on 6 GB). Enable **tiled sampling** flags
  (`--cleaner_tiled`, `--vae_encoder_tiled`, `--vae_decoder_tiled`,
  `--cldm_tiled`) if OOM.
- **Our caching config (for the ×4 face pass):** `--task face --upscale 4`
  (face-specialized SwinIR-Face stage 1 + IRControlNet), `--version v2.1`,
  `--cfg_scale 8`, `--noise_aug 0`. Verify upscale=4 behavior on the pilot.
- **Caching settings:** **10 sampling steps, fp16, tiling on.** Do NOT cache at
  50 steps.
- **Caching cost (expectation):** ~1–1.5 s/image on H100 @ 10 steps; on a 6 GB
  laptop GPU expect **tens of seconds/image**. 2k pilot ≈ overnight; 10k ≈ a
  few days on one machine. **Split across both laptops to ~halve wall-clock**
  (offline preprocessing, does not violate "train only on my laptop").
- **Fallback teachers:** (a) **HYPIR** (XPixel, Jul 2025) — reported to
  outperform DiffBIR and be much faster; revisit as teacher if DiffBIR caching
  is too slow or quality-limited. (b) **OSDFace** (one-step → caches fast);
  cost: weaker distillation narrative. Use a fallback only if blocked.

### 4.3 Data staging plan
| Stage | Train images | Val | Purpose |
|------|--------------|-----|---------|
| Pilot | 2,000 | ~200 | Get the whole loop working; catch bugs cheaply. |
| Development | 10,000 | 1,000 (fixed) | Stable metrics + all ablations. |
| Scale-up | up to ~27,000 | 1,000 (fixed) | Only if 10k shows quality still climbing. |
| **Held-out test** | **2,000–3,000** | — | Documented by index; **never touched** during dev. Paper numbers come from here. |

- Distillation is **data-efficient** (dense teacher supervision), so we likely
  do **not** need all 30k. Plot **quality vs training-set size** — that curve
  feeds the frontier story.
- **Resolution:** anchor **512×512 ×4** (teacher's native comfort zone;
  outputting 256 would push the teacher off-distribution and lower the ceiling).

---

### 4.4 Refactor plan — keep / strip / add (against current repo)
Principle: **refactor in place on a branch (`distill-face`); do not rewrite.**
Keep the old from-scratch pipeline runnable — "distilled student vs. identical
backbone trained from scratch (old Hi-MambaSR)" is a key paper ablation.

- **Keep as-is:** frozen VAE + slicing/tiling · bf16 · 8-bit AdamW · grad
  accumulation · EMA + CPU offload · `micro_batch_decode` · resumable loader ·
  fault-tolerant logging · validation plotting.
- **Keep, repurpose:** `modules/UNet.py` (Mamba2/Swin) → **student backbone**,
  minus diffusion-timestep conditioning.
- **Strip / gate behind a config flag (don't delete):** `modules/Diffusion.py`
  sampling; GAN path (`Discriminator.py`, `DualPathDiscriminator.py`, R1);
  the 8-loss stack (FFT, Sobel edge, color, InfoNCE, VGG). May reintroduce a
  light GAN late.
- **Add (new files):** blind-degradation module · offline teacher-caching
  script · cached-triples dataset (replaces on-the-fly bicubic in
  `data_loader.py`) · identity loss · slimmed distillation `training_step`
  (edit `HiMambaSR.py`) · evaluation script (perceptual + identity + frontier).
- **Edit for wiring:** `scripts/model_config.py` (`_initialize_model` builds
  VAE + UNet — this is where the student gets instantiated in Phase 5),
  `conf/config_mamba.yaml` (new `distill` config).

### 4.5 Build order (phased; each phase has a "done" gate)
1. **DiffBIR env** running on the 6 GB machine (tiled/fp16, `--captioner none`).
   *Done:* restores one demo face @ 512 without OOM.
2. **Blind degradation module** (Real-ESRGAN-style, seeded/fixed).
   *Done:* identical LR regenerable from HR deterministically.
3. **Offline caching (2k pilot):** HR → degrade → DiffBIR → save
   {LR, teacher-SR, teacher-latent, HR}. *Done:* 2k cache on disk, spot-checked.
4. **Cached-triples dataset.** *Done:* a batch loads with correct shapes/ranges.
5. **Distillation `training_step`** (latent-match to teacher only, first).
   *Done:* loss drops and decoded outputs track the teacher on the pilot.
6. **Identity loss** (ArcFace/AdaFace). *Done:* identity metric improves without
   collapsing to blur.
7. **Evaluation + frontier logging.** *Done:* one results-table row on held-out.

Only scale 2k → 10k after Phase 7 is healthy. Code is delivered **per phase**,
matched to actual signatures — not all at once.

### 4.6 Environment & platform notes
- **OS:** if on Windows, use **WSL2 (Ubuntu)** or native Linux. `mamba-ssm` /
  `causal-conv1d` (needed by the student) are very painful on native Windows;
  the whole stack (xformers, DiffBIR) is smoother on Linux.
- **⚠️ GPU-generation caveat (important):** the two laptops differ.
  - **RTX 4050 Laptop (Ada, sm_89, 6 GB):** mature support; DiffBIR's default
    torch 2.2.2 works; already ran the Mamba stack before. **Recommended for the
    DiffBIR teacher-caching pass.**
  - **RTX PRO 500 Blackwell Laptop (sm_120, 6 GB):** bleeding-edge; needs a
    **newer CUDA 12.8+ / PyTorch 2.7+** build — torch 2.2.2 will likely fail
    with "no kernel image available." Prebuilt wheels for `mamba-ssm` /
    `causal-conv1d` / `xformers` may lag for sm_120; expect possible source
    builds.
  - Both are 6 GB, so either can train the student. **Plan:** run teacher
    caching on the 4050 (proven stack); bring up the Blackwell machine on a
    newer torch for student training when convenient. Using both personal
    laptops is fine (no cloud); caching is offline preprocessing.

## 5. Landscape & positioning (who our neighbors and baselines are)

**We must sit *near* these so they are baselines, and win on the training-budget
frontier + identity axis they don't address.**

- **DiffBIR** (ECCV 2024) — our **teacher**; SD 2.1 + IRControlNet, two-stage.
- **StableSR** — time-aware encoder steering frozen SD (no layer copies).
- **BFRffusion** — SD prior specialized for blind face restoration.
- **OSDFace** (CVPR 2025) — **closest neighbor.** One-step diffusion *face*
  restoration with a **facial identity loss** + GAN on a pretrained T2I prior;
  SOTA on CelebA-Test; ~25% fewer params / ~23% faster than OSEDiff.
  → A reviewer *will* cite this. **Use it as a baseline.**
- **OSEDiff** — one-step diffusion for real-world SR (natural images).
- **ControlMambaIR** (arXiv, Jun 2025) — Mamba as a ControlNet-style control
  net for diffusion IR (derain/deblur/denoise); concludes Mamba is well-suited
  as a diffusion control network. **Not SR, not faces** → a neighbor to
  differentiate from, not to copy.
- **Mamba-SR backbones:** MambaIR (ECCV 2024, first Mamba IR, beats SwinIR
  ~0.45 dB), Hi-Mamba, DVMSR (distilled light Mamba SR), FSSM.

### Our daylight (what none of them occupy)
OSDFace/OSEDiff optimize **inference** cost and are **trained on datacenter
GPUs**. **No one characterizes *training* cost / trainability on consumer 6 GB
hardware.** Our axis = **quality per unit of training budget, via offline
distillation, with identity anchoring, on 6 GB.** Novelty rests on the honest
**frontier** + rigor, not on a brand-new mechanism.

---

## 6. Constraints (hard)

- **Student training: 6 GB VRAM laptop only.** No cloud, no second machine for
  training.
- **Teacher pass: offline preprocessing**, may use the second laptop
  (RTX 4050, 6 GB) in parallel — this is not "training."
- **Storage:** main laptop 1 TB, second laptop 512 GB. **Storage is NOT the
  bottleneck** — full 30k cache (teacher outputs + HR + LR + fp16 latents)
  is well under ~50 GB @ 512px. Bottlenecks are the one-time teacher pass and
  the student's per-epoch speed (both scale with #images, not disk).

---

## 7. Evaluation plan

- **Primary (perceptual/realism):** LPIPS, FID, and no-reference IQA
  (NIQE, MUSIQ, CLIPIQA, MANIQA).
- **Identity:** face-recognition embedding cosine (ArcFace/AdaFace) — mirrors
  the NTIRE face-restoration protocol (IQA + AdaFace identity check).
- **Distortion (secondary, report but do not optimize):** PSNR, SSIM.
- **Frontier:** quality vs {VRAM, GPU-hours, params, training-set size} curves.
- **Fairness:** equal-compute / equal-budget comparisons; fixed degradation set;
  documented test split. Consider a small **user study** for perceptual claims.
- **Reproducibility rule (from old repo, keep it):** only report metrics
  regenerable from a committed config + saved checkpoint; keep distortion and
  perceptual claims separate.

---

## 8. Open decisions & next steps

- [ ] **ACTIVE — Phase 1:** get DiffBIR v2.1 running on 6 GB (tiled/fp16,
      `--captioner none`); smoke-test one demo face. (See §4.5 for all phases.)
- [ ] Phase 2: build the seeded blind-degradation module.
- [ ] Phase 3: run the **2k pilot cache** (`--task face --upscale 4`).
- [ ] Confirm student = **one-pass latent SR** mapper (proposed; pending
      lead sign-off) vs. keeping a few-step formulation.
- [ ] Decide exact distillation supervision (pixel output vs +latents vs
      +features).
- [ ] Finalize identity loss (ArcFace vs AdaFace) and its weight; characterize
      the **identity ↔ realism trade-off** (can become a contribution).
- [ ] Decide whether/when a light GAN term is needed.
- [ ] Focused related-work sweep on **face-SR distillation** specifically,
      to lock baselines & confirm daylight before writing.
- [ ] Lock student architecture/size (reuse Hi-MambaSR backbone vs slim variant).

---

## 9. Risks & caveats (say these out loud)

- **Ceiling = teacher.** Student quality can't exceed DiffBIR's own face outputs
  on our blind regime. Validate teacher quality early.
- **Identity vs realism tension.** Hard identity pressure can drag the student
  back toward safe blur. Characterize the trade-off; don't hide it.
- **Crowded neighborhood.** OSDFace/OSEDiff/ControlMambaIR are close. Novelty is
  narrow and rides on the frontier framing + rigor. Position carefully.
- **Novelty not yet certified.** A proper related-work sweep is still owed
  before committing to writing.
- **"Beat SOTA" is banned as a headline.** From 6 GB vs datacenter-trained
  methods, that claim invites an instant equal-compute rejection.

---

## Update Protocol

Keep this document current and internally consistent:

1. **Bump `Document version`** (v0.1 → v0.2 …) and **`Last updated`** on any edit.
2. **Add a changelog entry** below (date + one-line summary of what changed).
3. When the approach changes, **edit the relevant section in place** — don't
   leave stale guidance. Mark abandoned ideas as `~~struck through~~` with a
   one-line reason if worth remembering.
4. Record **new findings** in the most relevant section AND, if they change the
   plan, in §8 (next steps) and §9 (risks).
5. New code / repo change → note what it is, where it lives, and what it
   supersedes.

### Changelog
- **2026-07-16 — v0.2** — Reviewed full codebase (`model_config.py` etc.).
  Confirmed **VAE = `sd-vae-ft-mse`, compatible with DiffBIR latents** (no VAE
  bridge). Pulled DiffBIR setup: install via conda py3.10 + requirements
  (torch 2.2.2), weights auto-download, **`--captioner none` + tiled flags** for
  6 GB, our pass = `--task face --upscale 4 --version v2.1`. Added refactor
  plan (§4.4 keep/strip/add), phased build order (§4.5), and environment notes
  (§4.6) incl. **Blackwell (sm_120) needs newer CUDA/torch**; recommend caching
  on the RTX 4050. Noted **HYPIR** as a faster/stronger fallback teacher.
  Started **Phase 1**.
- **2026-07-16 — v0.1** — Initial document. Committed **DiffBIR v2.1** as teacher.
  Framing locked: distillation + identity-anchored, training-budget frontier on
  6 GB. Diagnosis of Hi-MambaSR (no pretrained prior; regression+GAN not real
  diffusion; over-stacked losses; decode-every-step slowness; DIV2K/bicubic;
  no identity loss). Data plan: 512 ×4, staged 2k→10k→~27k, fixed test split.
  Landscape/positioning captured (OSDFace closest neighbor).
