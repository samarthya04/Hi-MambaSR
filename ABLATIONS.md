# Ablation Matrix

The repository now exposes ablation-ready switches through config instead of manual code edits.

## Current Ablation Configs

- `conf/ablation_no_fft.yaml`
- `conf/ablation_no_gan.yaml`
- `conf/ablation_no_swin.yaml`
- `conf/ablation_no_mamba.yaml`
- `conf/ablation_no_tta.yaml`

## What They Measure

- `no_fft`: effect of the frequency-domain loss
- `no_gan`: effect of adversarial supervision
- `no_swin`: effect of deep-window attention blocks
- `no_mamba`: effect of the Mamba bottleneck
- `no_tta`: effect of self-ensemble at inference time

## Run The Full Matrix

```bash
python scripts/run_ablation_matrix.py --checkpoint models/checkpoints/last.ckpt
```

## Additional Recommended Ablations

Add these as follow-up configs when compute is available:

- `scan_directions=2` vs `4`
- `mamba_d_state=32` vs `64`
- `validation_timesteps=25` vs `50`
- `use_channel_attention=true` vs `false`
- `ema_decay=0.999` vs `ema off`
