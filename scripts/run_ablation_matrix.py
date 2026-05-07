import argparse
import subprocess
import sys
from pathlib import Path


ABLATION_CONFIGS = [
    "ablation_no_fft",
    "ablation_no_gan",
    "ablation_no_swin",
    "ablation_no_mamba",
    "ablation_no_tta",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Hi-MambaSR ablation matrix.")
    parser.add_argument("--python", default=sys.executable, help="Python executable to use.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional checkpoint for test-only ablations such as ablation_no_tta.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    failures = []

    for config_name in ABLATION_CONFIGS:
        command = [args.python, str(repo_root / "train_model.py"), "-cn", config_name]
        if args.checkpoint and config_name == "ablation_no_tta":
            command.append(f"model.load_model={args.checkpoint}")
        print(f"\n=== Running {config_name} ===")
        print(" ".join(command))
        result = subprocess.run(command, cwd=repo_root)
        if result.returncode != 0:
            failures.append(config_name)

    if failures:
        print(f"\nAblation runs failed: {', '.join(failures)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
