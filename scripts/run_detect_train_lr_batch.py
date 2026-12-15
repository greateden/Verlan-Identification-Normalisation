#!/usr/bin/env python3
"""Run the frozen baseline with seeds 1 to 20 and log the combined output."""

import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    log_path = logs / f"detect_train_lr_{datetime.now():%Y%m%d_%H%M%S}.out"
    print(f"Writing training output to {log_path}")
    with log_path.open("x", encoding="utf-8") as log:
        for seed in range(1, 21):
            command = [sys.executable, "-m", "src.detect.detect_train_lr", "--seed", str(seed)]
            print(f"Training with seed {seed}", file=log, flush=True)
            with subprocess.Popen(
                command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            ) as process:
                for line in process.stdout:
                    sys.stdout.write(line)
                    log.write(line)
                status = process.wait()
            print(f"Seed {seed} exited with status {status}", file=log, flush=True)
            if status:
                return status
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
