import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the canonical Hi-MambaSR benchmark matrix.")
    parser.add_argument("--config-name", default="config_benchmark_standard", help="Hydra config name to use.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint or .pth weights to evaluate.")
    parser.add_argument("--python", default=sys.executable, help="Python executable to use.")
    parser.add_argument(
        "--extra-override",
        action="append",
        default=[],
        help="Additional Hydra overrides. Can be passed multiple times.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    command = [
        args.python,
        str(repo_root / "evaluate_model.py"),
        "-cn",
        args.config_name,
        f"model.load_model={args.checkpoint}",
    ]
    command.extend(args.extra_override)

    print("Running benchmark matrix:")
    print(" ".join(command))
    return subprocess.run(command, cwd=repo_root).returncode


if __name__ == "__main__":
    raise SystemExit(main())
