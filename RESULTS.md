# Results Workflow

This project uses a canonical, scriptable results pipeline:

1. Train with `train_model.py` (adaptive fine-tuning triggers automatically when metrics plateau).
2. Evaluate standard benchmarks with `evaluate_model.py` or `scripts/run_benchmark_matrix.py`.
3. Run component ablations with `scripts/run_ablation_matrix.py`.
4. Generate figures from the same logs and result CSVs with `generate_figures.py`.

## Canonical Outputs

- Benchmark matrix CSV: `evaluation_results/hi_mambasr_v2_benchmarks.csv`
- Ablation CSVs: `evaluation_results/ablation_*.csv`
- Local training curves: `logs/csv_logs/**/metrics.csv`
- Figures: `figures/*.png`
- Validation snapshots: `outputs/validations/*.png`

## Recommended Benchmark Command

```bash
python scripts/run_benchmark_matrix.py \
  --checkpoint models/checkpoints/last.ckpt
```

## Recommended Ablation Command

```bash
python scripts/run_ablation_matrix.py \
  --checkpoint models/checkpoints/last.ckpt
```

## Reporting Rules

- Use the benchmark CSVs under `evaluation_results/` as the source of truth for tables.
- Use `logs/csv_logs/**/metrics.csv` as the source of truth for training curves.
- Only report metrics that can be regenerated from a committed config and a saved checkpoint.
- Keep distortion-oriented and perceptual-oriented claims separate in the paper.
