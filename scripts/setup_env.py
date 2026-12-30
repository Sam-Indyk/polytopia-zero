"""Set this repo up on a new machine, then prove that it works.

    python3.12 scripts/setup_env.py           # install, then check  (Linux)
    py -3.12 scripts/setup_env.py             # the same on Windows
    ... scripts/setup_env.py --check          # only check an existing install
    ... scripts/setup_env.py --check --full   # and run the whole test suite

Uses only the standard library. Everything goes into .venv/, and running it
again is safe.

The check proves the pieces a training run leans on: torch computes on the GPU
if there is one, the ruleset matches the cached wiki, the replay gate passes,
and a two-iteration training run writes a checkpoint and resumes from it. The
training run uses a temporary folder, so it can never overwrite a real one.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

# The versions every result in docs/TRAINING_LOG.md was measured with.
# Blackwell GPUs need cu128 or newer.
TORCH = "torch==2.11.0"
PINS = ["numpy==2.4.*", "numba==0.66.*"]
TORCH_INDEX = {
    "cu128": "https://download.pytorch.org/whl/cu128",
    "cpu": "https://download.pytorch.org/whl/cpu",
    "pypi": None,       # for networks that can reach PyPI but not pytorch.org
}

GPU_PROBE = """
import torch
print("torch", torch.__version__, "| gpus", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    x = torch.ones(256, 256, device=f"cuda:{i}")
    assert float((x @ x)[0, 0]) == 256.0
    print(f"  cuda:{i} {p.name}, {p.total_memory / 1e9:.0f} GB: computes")
"""


def step(text: str) -> None:
    print(f"\n== {text}", flush=True)


def run(cmd: list) -> str:
    """Run in the repo, echo the output, and stop the script on failure."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    p = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, env=env, text=True,
                         encoding="utf-8", errors="replace",
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    lines = []
    for line in p.stdout:
        lines.append(line)
        # The console may be cp1252, which cannot print everything.
        enc = sys.stdout.encoding or "ascii"
        sys.stdout.write(line.encode(enc, "replace").decode(enc))
        sys.stdout.flush()
    if p.wait() != 0:
        sys.exit(f"\nFAILED (exit {p.returncode}): {' '.join(str(c) for c in cmd)}")
    return "".join(lines)


def has_nvidia() -> bool:
    smi = shutil.which("nvidia-smi")
    return bool(smi) and subprocess.run([smi, "-L"], capture_output=True).returncode == 0


def install(torch_build: str) -> None:
    step("Virtual environment")
    if not PY.exists():
        if sys.version_info[:2] != (3, 12):
            sys.exit(f"This is Python {sys.version.split()[0]}; the project uses 3.12. "
                     "Run this script with python3.12 (Linux) or py -3.12 (Windows).")
        run([sys.executable, "-m", "venv", VENV])
    print(PY)

    if torch_build == "auto":
        torch_build = "cu128" if has_nvidia() else "cpu"
    step(f"PyTorch ({torch_build})")
    index = TORCH_INDEX[torch_build]
    run([PY, "-m", "pip", "install", "-q", TORCH, *(["--index-url", index] if index else [])])

    step("PolyZero and its dependencies")
    run([PY, "-m", "pip", "install", "-q", *PINS, "-e", ".[dev]"])


def check(full: bool) -> None:
    if not PY.exists():
        sys.exit("Not installed yet. Run this script without --check first.")
    step("PyTorch and GPUs")
    out = run([PY, "-c", GPU_PROBE])
    if has_nvidia() and "computes" not in out:
        sys.exit("FAILED: this machine has an NVIDIA GPU, but torch cannot use it. "
                 "Re-run the install with --torch cu128.")

    step("Ruleset against the cached wiki")
    run([PY, "scripts/check_ruleset.py"])

    step("Tests" if full else "Replay gate (--full runs every test)")
    run([PY, "-m", "pytest", *([] if full else ["tests/golden"])])

    step("Training: two iterations, then resume for a third")
    with tempfile.TemporaryDirectory() as tmp:
        train = [PY, "-m", "polytrain.train_league", "--smoke", "--games", "4",
                 "--rollout", "16", "--save-every", "1", "--out", tmp, "--auto-resume"]
        run([*train, "--iters", "2"])
        if not (Path(tmp) / "latest.pt").exists():
            sys.exit("FAILED: training wrote no checkpoint")
        if "resumed" not in run([*train, "--iters", "3"]).lower():
            sys.exit("FAILED: training did not resume from its checkpoint")
    step("PolyZero is ready on this machine.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="only check an existing install")
    ap.add_argument("--full", action="store_true", help="run the whole test suite in the check")
    ap.add_argument("--torch", default="auto", choices=("auto", *TORCH_INDEX),
                    help="torch build; auto picks cu128 when an NVIDIA GPU is present")
    args = ap.parse_args()
    if not args.check:
        install(args.torch)
    check(args.full)


if __name__ == "__main__":
    main()
