"""Sharded storage for cached residual-stream activations.

Activations are written once by ``scripts/extract_activations.py`` as float16
``.npy`` shards of ``SHARD_SIZE`` rows each, then streamed back during SAE
training. Float16 halves the disk footprint; rows are promoted to float32 when a
batch is built.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import numpy as np
import torch

from sparselab.utils import ensure_dir

# Rows per shard file. 262144 rows of 256 float16 values is 128 MiB.
SHARD_SIZE = 262144

# Activations are rescaled so the mean row norm equals sqrt(d_in), the norm a
# unit-variance Gaussian vector would have. This makes learning rates portable.
NORM_TARGET_FACTOR = 1.0


def shard_name(index: int) -> str:
    """File name of shard ``index``."""
    return f"shard_{index:05d}.npy"


class ActivationShardWriter:
    """Accumulates activation rows and flushes a shard whenever one fills up."""

    def __init__(self, out_dir: str | Path, d_in: int, shard_size: int = SHARD_SIZE) -> None:
        if d_in <= 0 or shard_size <= 0:
            raise ValueError("d_in and shard_size must be positive")
        self.out_dir = ensure_dir(out_dir)
        self.d_in = d_in
        self.shard_size = shard_size
        self._buffer: List[np.ndarray] = []
        self._buffered_rows = 0
        self.n_shards = 0
        self.n_rows = 0

    def add(self, rows: torch.Tensor) -> None:
        """Append a ``[n, d_in]`` tensor of activations."""
        if rows.ndim != 2 or rows.shape[1] != self.d_in:
            raise ValueError(f"expected [n, {self.d_in}] rows, got {tuple(rows.shape)}")
        self._buffer.append(rows.detach().to(torch.float16).cpu().numpy())
        self._buffered_rows += rows.shape[0]
        # Flush as many full shards as the buffer now holds.
        while self._buffered_rows >= self.shard_size:
            self._flush(self.shard_size)

    def _flush(self, n_rows: int) -> None:
        """Write the first ``n_rows`` buffered rows as the next shard."""
        merged = np.concatenate(self._buffer, axis=0)
        shard, rest = merged[:n_rows], merged[n_rows:]
        np.save(self.out_dir / shard_name(self.n_shards), shard)
        self.n_shards += 1
        self.n_rows += shard.shape[0]
        self._buffer = [rest] if rest.shape[0] else []
        self._buffered_rows = rest.shape[0]

    def close(self) -> None:
        """Flush the final, possibly short, shard."""
        if self._buffered_rows > 0:
            self._flush(self._buffered_rows)


class ShardedActivations:
    """Read access to a directory of shards, split into train and validation.

    The last ``val_fraction`` of the shards (at least one row group) form the
    validation split so no row is ever seen in both.
    """

    def __init__(self, shard_dir: str | Path, val_fraction: float = 0.05) -> None:
        self.shard_dir = Path(shard_dir)
        self.paths = sorted(self.shard_dir.glob("shard_*.npy"))
        if not self.paths:
            raise FileNotFoundError(f"no activation shards in {self.shard_dir}")
        if not 0.0 < val_fraction < 0.5:
            raise ValueError("val_fraction must be in (0, 0.5)")
        n_val = max(1, int(round(len(self.paths) * val_fraction)))
        self.train_paths = self.paths[:-n_val]
        self.val_paths = self.paths[-n_val:]
        if not self.train_paths:
            # A single-shard corpus: fall back to splitting rows of that shard.
            self.train_paths = self.paths
            self.val_paths = self.paths
        self.d_in = int(np.load(self.paths[0], mmap_mode="r").shape[1])

    @staticmethod
    def load_shard(path: Path) -> torch.Tensor:
        """Load one shard as a float32 tensor."""
        arr = np.load(path)
        return torch.from_numpy(arr.astype(np.float32))

    def norm_scale(self, n_rows: int = 65536) -> float:
        """Scale that brings the mean row norm to ``sqrt(d_in)``."""
        sample = self.load_shard(self.train_paths[0])[:n_rows]
        mean_norm = sample.norm(dim=1).mean().item()
        if mean_norm <= 0:
            raise ValueError("activations have zero norm; extraction failed")
        return NORM_TARGET_FACTOR * (self.d_in ** 0.5) / mean_norm

    def val_tensor(self, max_rows: Optional[int] = None) -> torch.Tensor:
        """Concatenate the validation shards, optionally truncated."""
        parts = [self.load_shard(p) for p in self.val_paths]
        out = torch.cat(parts, dim=0)
        return out[:max_rows] if max_rows is not None else out


def batch_iterator(
    acts: ShardedActivations,
    batch_size: int,
    seed: int,
    scale: float = 1.0,
) -> Iterator[torch.Tensor]:
    """Yield an endless stream of shuffled training batches.

    One shard is held in memory at a time. Shard order is reshuffled every
    pass and rows inside a shard are permuted, which is close enough to a full
    shuffle for activations that were already written in random-token order.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(len(acts.train_paths))
        for idx in order:
            shard = acts.load_shard(acts.train_paths[idx]) * scale
            perm = torch.from_numpy(rng.permutation(shard.shape[0]))
            shard = shard[perm]
            # Drop the ragged tail so every batch has the same shape.
            n_full = shard.shape[0] // batch_size
            for b in range(n_full):
                yield shard[b * batch_size:(b + 1) * batch_size]


def split_counts(n_rows: int, val_fraction: float) -> Tuple[int, int]:
    """Return ``(n_train, n_val)`` row counts for a given total."""
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    n_val = max(1, int(n_rows * val_fraction))
    return n_rows - n_val, n_val
