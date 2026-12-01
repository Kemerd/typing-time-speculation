"""Training loop for sparse autoencoders.

``train`` streams batches from sharded activations, applies the learning-rate
schedule, keeps the decoder at unit norm, resamples dead features on a fixed
cadence, and evaluates on held-out activations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from sparselab.config import (
    DataConfig,
    ExperimentConfig,
    SAEConfig,
    TrainConfig,
    TransformerConfig,
)
from sparselab.data.activations import ShardedActivations, batch_iterator
from sparselab.eval import evaluate_sae
from sparselab.losses import compute_losses
from sparselab.models.sae import BaseSAE, build_sae
from sparselab.resample import resample_dead_features
from sparselab.schedules import l1_coeff_at_step, lr_at_step
from sparselab.utils import (
    MetricLogger,
    ensure_dir,
    format_eval_line,
    format_step_line,
    get_device,
    save_json,
    set_seed,
)

# Gradient norm is clipped to this value on every step, before the optimizer.
GRAD_CLIP_NORM = 1.0

# Steps over which the L1 coefficient ramps from zero to its target.
L1_WARMUP_STEPS = 2000


@dataclass
class TrainResult:
    """What ``train`` hands back to its caller."""

    sae: BaseSAE
    final_eval: Dict[str, float]
    history: List[Dict[str, float]]
    n_resampled: int


def _set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    """Write ``lr`` into every parameter group."""
    for group in optimizer.param_groups:
        group["lr"] = lr


def save_checkpoint(sae: BaseSAE, cfg: ExperimentConfig, out_dir: Path, step: int) -> Path:
    """Persist weights and config so ``load_checkpoint`` can restore them."""
    path = out_dir / "sae.pt"
    torch.save({"state_dict": sae.state_dict(), "config": cfg.to_dict(), "step": step}, path)
    return path


def load_checkpoint(path: str | Path, device: str = "cpu") -> Tuple[BaseSAE, ExperimentConfig]:
    """Rebuild an autoencoder and its config from a file written by ``save_checkpoint``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no checkpoint at {path}")
    blob = torch.load(path, map_location="cpu")
    raw = blob["config"]
    cfg = ExperimentConfig(
        name=raw["name"],
        seed=raw["seed"],
        transformer=TransformerConfig(**raw["transformer"]),
        sae=SAEConfig(**raw["sae"]),
        data=DataConfig(**raw["data"]),
        train=TrainConfig(**raw["train"]),
    )
    sae = build_sae(cfg.sae)
    sae.load_state_dict(blob["state_dict"])
    return sae.to(device), cfg


def train(
    cfg: ExperimentConfig,
    acts: ShardedActivations,
    out_dir: str | Path,
    logger: Optional[MetricLogger] = None,
) -> TrainResult:
    """Train one autoencoder and return it with its final held-out metrics."""
    if acts is None:
        raise ValueError("acts must be provided")
    cfg.validate()
    set_seed(cfg.seed)
    device = torch.device(get_device(cfg.train.device))
    out_path = ensure_dir(out_dir)
    own_logger = logger is None
    logger = logger or MetricLogger(out_path)

    tc = cfg.train
    sae = build_sae(cfg.sae).to(device)
    optimizer = torch.optim.Adam(sae.parameters(), lr=tc.lr, betas=(0.9, 0.999))
    scale = acts.norm_scale()
    batches = batch_iterator(acts, tc.batch_size, cfg.data.seed, scale=scale)
    val_acts = acts.val_tensor() * scale

    history: List[Dict[str, float]] = []
    final_eval: Dict[str, float] = {}
    n_resampled = 0
    sae.train()

    for step in range(1, tc.steps + 1):
        batch = next(batches).to(device, non_blocking=True)
        lr = lr_at_step(step, tc.steps, tc.lr, tc.warmup_steps, tc.decay_start)
        _set_lr(optimizer, lr)

        out = sae(batch)
        l1_coeff = l1_coeff_at_step(step, cfg.sae.l1_coeff, L1_WARMUP_STEPS)
        losses = compute_losses(sae, batch, out, cfg.sae, l1_coeff)

        optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        if cfg.sae.normalize_decoder:
            sae.remove_parallel_grad_()
        torch.nn.utils.clip_grad_norm_(sae.parameters(), GRAD_CLIP_NORM)
        optimizer.step()
        if cfg.sae.normalize_decoder:
            sae.normalize_decoder_()
        sae.update_activity(out.features.detach())

        # Dead features are resampled on a fixed cadence; 0 disables it.
        if tc.resample_every > 0 and step % tc.resample_every == 0 and step < tc.steps:
            n = resample_dead_features(sae, optimizer, batch)
            n_resampled += n
            logger.line(f"resample step {step:05d} features {n}")

        if step % tc.log_every == 0:
            row = {k: float(v) for k, v in losses.items()}
            row["lr"] = lr
            history.append({"step": step, **row})
            logger.line(format_step_line(step, row))
            logger.log(step, "train", row)

        if step % tc.eval_every == 0 or step == tc.steps:
            final_eval = evaluate_sae(sae, val_acts, device=str(device))
            sae.train()
            logger.line(format_eval_line(step, final_eval))
            logger.log(step, "eval", final_eval)

    save_checkpoint(sae, cfg, out_path, tc.steps)
    save_json({"run": cfg.name, **final_eval}, out_path / "final.json")
    if own_logger:
        logger.close()
    return TrainResult(sae=sae, final_eval=final_eval, history=history, n_resampled=n_resampled)
