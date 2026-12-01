"""Small helpers shared by the library and the scripts: seeding, devices, JSON
I/O, timers and the training-run logger."""

from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch so a run is reproducible on one machine.

    A negative seed is rejected early because it almost always means a config
    key was left unset and defaulted to a sentinel.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer: str = "auto") -> torch.device:
    """Resolve a device string. ``auto`` picks cuda when present, else cpu."""
    if prefer == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(prefer)


def count_params(module: torch.nn.Module) -> int:
    """Number of trainable parameters in ``module``."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def human_count(n: int) -> str:
    """Format a count as 1.2K / 3.4M / 5.6B for log lines."""
    if n < 0:
        raise ValueError("count must be non-negative")
    for unit, scale in (("B", 1_000_000_000), ("M", 1_000_000), ("K", 1_000)):
        if n >= scale:
            return f"{n / scale:.1f}{unit}"
    return str(n)


def ensure_dir(path: str | os.PathLike) -> Path:
    """Create ``path`` (and parents) if missing and return it as a Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Any, path: str | os.PathLike) -> None:
    """Write ``obj`` as pretty UTF-8 JSON, creating parent directories."""
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")


def load_json(path: str | os.PathLike) -> Any:
    """Read a UTF-8 JSON file."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


class Timer:
    """Context manager that records wall-clock seconds in ``.elapsed``."""

    def __init__(self) -> None:
        self.elapsed = 0.0
        self._start = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed = time.perf_counter() - self._start


def chunked(seq, size: int):
    """Yield consecutive slices of ``seq`` with at most ``size`` items each."""
    if size <= 0:
        raise ValueError("size must be positive")
    for start in range(0, len(seq), size):
        yield seq[start:start + size]


def format_step_line(step: int, metrics: Dict[str, float]) -> str:
    """Render one fixed-width training line.

    The layout is deliberately stable: the log parsers in ``scripts`` and the
    plots in the write-ups rely on the ``step NNNNN loss ... mse ... l0 ...``
    order.
    """
    return (
        f"step {step:05d} loss {metrics.get('loss', float('nan')):.4f} "
        f"mse {metrics.get('mse', float('nan')):.4f} "
        f"l0 {metrics.get('l0', float('nan')):.1f} "
        f"lr {metrics.get('lr', float('nan')):.2e}"
    )


def format_eval_line(step: int, metrics: Dict[str, float]) -> str:
    """Render one evaluation line, printed every ``eval_every`` steps."""
    return (
        f"eval step {step:05d} mse {metrics['mse']:.4f} "
        f"ev {metrics['explained_variance']:.4f} "
        f"l0 {metrics['l0']:.1f} dead {metrics['dead_rate']:.3f}"
    )


class MetricLogger:
    """Writes human-readable lines to a stream and structured rows to JSONL."""

    def __init__(self, out_dir: Optional[str | Path] = None, stream=None) -> None:
        self.stream = stream if stream is not None else sys.stdout
        self.jsonl_path: Optional[Path] = None
        self._fh = None
        self._t0 = time.time()
        if out_dir is not None:
            d = ensure_dir(out_dir)
            self.jsonl_path = d / "metrics.jsonl"
            self._fh = open(self.jsonl_path, "a", encoding="utf-8")

    def line(self, text: str) -> None:
        """Print one free-form line."""
        print(text, file=self.stream, flush=True)

    def log(self, step: int, kind: str, metrics: Dict[str, Any]) -> None:
        """Append a structured row; ``kind`` is ``train`` or ``eval``."""
        if self._fh is None:
            return
        row = {"step": step, "kind": kind, "t": round(time.time() - self._t0, 3)}
        row.update(metrics)
        self._fh.write(json.dumps(row, sort_keys=True) + "\n")
        self._fh.flush()

    def close(self) -> None:
        """Flush and close the JSONL file if one was opened."""
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "MetricLogger":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
