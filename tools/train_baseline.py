from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from roadseg.training import run_training
from roadseg.utils import load_yaml


def main():
    parser = argparse.ArgumentParser(description="Train the included multi-task U-Net baseline.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    run_training(cfg)

if __name__ == "__main__":
    main()
