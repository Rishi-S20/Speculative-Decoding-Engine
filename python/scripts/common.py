"""Bits shared by the scripts: command-line flags, model setup, timing and
saving results."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import GenerationConfig

PYTHON_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON_DIR))  # so `import specdec` works from anywhere

from specdec.models import DRAFT_MODEL, DTYPES, TARGET_MODEL, load_pair, pick_device  # noqa: E402

RESULTS_DIR = PYTHON_DIR / "results"


def base_parser(description: str) -> argparse.ArgumentParser:
    # Raw formatting keeps the usage examples in the scripts' docstrings intact.
    parser = argparse.ArgumentParser(description=description,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default=None, help="cpu, mps or cuda (default: best available)")
    parser.add_argument("--dtype", default="float32", choices=DTYPES)
    parser.add_argument("--draft", default=DRAFT_MODEL)
    parser.add_argument("--target", default=TARGET_MODEL)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--prompts-per-task", type=int, default=5)
    return parser


def setup(args):
    device = pick_device(args.device)
    dtype = DTYPES[args.dtype]
    print(f"device={device} dtype={dtype}  draft={args.draft}  target={args.target}")
    tokenizer, draft, target = load_pair(device, dtype, args.draft, args.target)
    eos = target.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    # Qwen's default generation config turns on sampling and a repetition
    # penalty of 1.1. Replace it with a plain one, so HF's `generate` does
    # exactly what our loop does (pure greedy unless we ask otherwise).
    eos = sorted(eos_ids)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos[0]
    for model in (draft, target):
        model.generation_config = GenerationConfig(eos_token_id=eos, pad_token_id=pad)
    return device, tokenizer, draft, target, eos_ids


def sync(device: torch.device) -> None:
    """GPU work is asynchronous; wait for it to finish before reading the clock."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def timed(device, fn):
    sync(device)
    start = time.perf_counter()
    out = fn()
    sync(device)
    return out, time.perf_counter() - start


def save_json(name: str, data) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(data, indent=2))
    print(f"saved {path}")
    return path
