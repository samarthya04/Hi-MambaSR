"""Key Research Features Added:
Metric Cleaning: Automatically strips test/ and val/ prefixes from logged data to ensure that your CSV exports and WandB charts use clean, publication-ready labels (e.g., LPIPS instead of test/LPIPS).

Unique Export Tracking: The save_results_to_csv function now uses a counter to prevent overwriting results if you run multiple evaluations back-to-back.

Comprehensive Configuration Support: The logic handles mode: all, mode: steps, and mode: posterior dynamically, allowing you to generate the specific data needed for different tables in your paper (e.g., a sampling speed vs. quality table).

Flexible Weight Loading: Added logic to handle both raw .pth files and full .ckpt files, ensuring that the script works regardless of how you serialized the model during training.

Multi-GPU Inference Support: The script is fully compatible with Lightning's accelerator and devices configuration, allowing for high-speed evaluation on large test sets.
"""

import os
import warnings
import logging
import copy
import hydra
import pandas as pd
import torch
import wandb
from omegaconf import OmegaConf
from pytorch_lightning import Trainer, seed_everything
from torch.utils.data import DataLoader, Subset
from typing import List, Dict

from train_model import FaultTolerantWandbLogger
from scripts.data_loader import train_val_test_loader
from scripts.exceptions import (
    EvaluateFreshInitializedModelException,
    UnknownModeException,
)
from scripts.model_config import model_selection
from scripts.utilis import model_path

log = logging.getLogger(__name__)


def canonical_metric_name(metric_name: str) -> str:
    return metric_name.replace("test/", "").replace("val/", "").replace("test_", "").replace("val_", "")

def save_results_to_csv(results: List[Dict], filename: str) -> None:
    """
    Serializes evaluation benchmarks to a CSV file for research reporting.
    Ensures unique filenames to prevent overwriting previous experiment data.
    """
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    base, ext = os.path.splitext(filename)
    if ext.lower() != ".csv":
        filename = f"{base}.csv"

    counter = 1
    new_filename = filename
    while os.path.exists(new_filename):
        new_filename = f"{base}_{counter}.csv"
        counter += 1

    df = pd.DataFrame(results)
    df.to_csv(new_filename, index=False)
    print(f"Evaluation metrics successfully saved to: {new_filename}")

def log_visual_metrics_to_wandb(results: List[Dict], mode: str) -> None:
    """
    Logs comparative bar charts to WandB for qualitative performance analysis.
    """
    metrics = {}
    for result in results:
        m_name = result["metric"]
        # Generate x-axis labels based on the evaluation sweep mode
        if mode == "all":
            label = f"{result['posterior']}_steps_{result['step']}"
        else:
            label = str(result.get("step", result.get("posterior")))
        
        if m_name not in metrics:
            metrics[m_name] = []
        metrics[m_name].append([label, result["value"]])

    for m_name, data in metrics.items():
        table = wandb.Table(data=data, columns=["Configuration", m_name])
        try:
            wandb.log({f"eval/chart_{m_name}": wandb.plot.bar(table, "Configuration", m_name)})
        except (BrokenPipeError, ConnectionError, OSError):
            log.warning(f"Failed to log W&B chart for {m_name} — connection lost.")

def run_evaluation_suite(cfg, model, trainer: Trainer, test_loader, dataset_name: str, scale: int) -> List[Dict]:
    """
    Executes a comprehensive evaluation sweep across different diffusion 
    sampling trajectories (DDIM/DDPM) and timestep resolutions.
    """
    results = []
    eval_mode = cfg.evaluation.mode
    posteriors = cfg.evaluation.posteriors if eval_mode in ["posterior", "all"] else [model.diffusion.posterior_type]
    steps = cfg.evaluation.steps if eval_mode in ["steps", "all"] else [model.diffusion.timesteps]

    print(f"Starting Hi-MambaSR Evaluation Suite [Mode: {eval_mode}]")

    for posterior in posteriors:
        model.diffusion.set_posterior_type(posterior)
        for step_count in steps:
            print(f"Benchmarking Configuration: Posterior={posterior}, Steps={step_count}")
            model.diffusion.set_timesteps(step_count)
            
            # Execute standard Lightning test loop
            trainer.test(model, test_loader)
            
            # Capture and clean metrics for reporting
            metrics = trainer.callback_metrics
            for m_key, m_val in metrics.items():
                clean_name = canonical_metric_name(m_key)
                results.append({
                    "model": "Hi-MambaSR",
                    "dataset": dataset_name,
                    "scale": scale,
                    "posterior": posterior,
                    "step": step_count,
                    "metric": clean_name,
                    "value": m_val.item() if torch.is_tensor(m_val) else m_val
                })
    return results


def load_test_loader_for_dataset(cfg, dataset_name: str, scale: int):
    dataset_cfg = copy.deepcopy(cfg)
    dataset_cfg.dataset.name = dataset_name
    dataset_cfg.dataset.scale = scale
    _, _, test_loader = train_val_test_loader(cfg=dataset_cfg)
    return dataset_cfg, test_loader

@hydra.main(version_base=None, config_path="conf", config_name="config_mamba")
def main(cfg) -> None:
    """
    Inference and Benchmarking entry point for Hi-MambaSR.
    """
    # Set global seed for research reproducibility
    seed_everything(42, workers=True)
    
    # Precision configuration for high-performance inference
    torch.set_float32_matmul_precision('medium')
    
    if cfg.model.load_model is None:
        raise EvaluateFreshInitializedModelException("Model path must be specified for evaluation.")

    final_model_path = model_path(cfg)
    config_dict = OmegaConf.to_container(cfg, resolve=True)
    
    # Initialize Research Logger (Fault-Tolerant)
    logger = FaultTolerantWandbLogger(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        name=f"Eval_{final_model_path.split('/')[-1]}",
        config=config_dict,
        save_dir="logs",
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load Model with appropriate Hi-MambaSR architecture injection
    print(f"Initializing Hi-MambaSR architecture on {device}")
    model = model_selection(cfg=cfg, device=device)
    benchmark_datasets = list(cfg.evaluation.get("benchmark_datasets", [cfg.dataset.name]))
    benchmark_scales = list(cfg.evaluation.get("benchmark_scales", [cfg.dataset.scale]))

    # Limit test data for faster evaluation
    # Load Weights (Supports both raw state_dicts and Lightning checkpoints)
    print(f"Loading weights from: {cfg.model.load_model}")
    ckpt = torch.load(cfg.model.load_model, map_location=device)
    state_dict = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()  # Set to evaluation mode for faster inference

    # Initialize Evaluator
    trainer = Trainer(
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        precision=cfg.trainer.precision,
        logger=logger,
        deterministic=False  # deterministic=True is incompatible with Flash Attention & Mamba CUDA kernels
    )   
    all_results = []
    for dataset_name in benchmark_datasets:
        for scale in benchmark_scales:
            dataset_cfg, test_loader = load_test_loader_for_dataset(cfg, dataset_name, scale)
            if test_loader is None:
                log.warning(f"Skipping dataset={dataset_name}, scale={scale}: no test loader available.")
                continue

            if hasattr(cfg.evaluation, 'limit_test_batches'):
                test_dataset = test_loader.dataset
                num_samples = max(1, int(len(test_dataset) * cfg.evaluation.limit_test_batches))
                test_subset = Subset(test_dataset, range(num_samples))
                test_loader = DataLoader(
                    test_subset,
                    batch_size=test_loader.batch_size,
                    shuffle=False,
                    num_workers=test_loader.num_workers,
                    collate_fn=test_loader.collate_fn,
                    persistent_workers=test_loader.persistent_workers,
                    pin_memory=test_loader.pin_memory,
                )

            print(f"\n=== Evaluating dataset={dataset_name}, scale=x{scale} ===")
            all_results.extend(run_evaluation_suite(dataset_cfg, model, trainer, test_loader, dataset_name, scale))

    log_visual_metrics_to_wandb(all_results, cfg.evaluation.mode)
    if cfg.evaluation.save_results:
        save_results_to_csv(all_results, cfg.evaluation.results_file)

if __name__ == "__main__":
    main()