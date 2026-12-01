"""Learning-rate and coefficient schedules.

All schedules are pure functions of the step index so they can be unit tested
without building an optimizer.
"""

from __future__ import annotations


def warmup_lr(step: int, base_lr: float, warmup_steps: int) -> float:
    """Linear warmup from zero to ``base_lr`` over ``warmup_steps`` steps.

    ``step`` is 1-indexed, so the very first optimizer step already gets a
    non-zero rate. After warmup the rate stays at ``base_lr``.
    """
    if warmup_steps <= 0:
        return base_lr
    if step >= warmup_steps:
        return base_lr
    return base_lr * step / warmup_steps


def linear_decay_lr(step: int, total_steps: int, base_lr: float, decay_start: float) -> float:
    """Hold ``base_lr`` until ``decay_start`` (a fraction), then decay to zero.

    ``decay_start`` of 0.8 means the last 20 percent of training is a straight
    line down to zero.
    """
    if not 0.0 <= decay_start <= 1.0:
        raise ValueError(f"decay_start must be in [0, 1], got {decay_start}")
    if total_steps <= 0:
        return base_lr
    boundary = decay_start * total_steps
    if step <= boundary:
        return base_lr
    remaining = max(total_steps - step, 0)
    span = max(total_steps - boundary, 1e-9)
    return base_lr * remaining / span


def lr_at_step(step: int, total_steps: int, base_lr: float,
               warmup_steps: int, decay_start: float) -> float:
    """Combined schedule: linear warmup, flat middle, linear decay at the end."""
    warm = warmup_lr(step, base_lr, warmup_steps)
    decay = linear_decay_lr(step, total_steps, base_lr, decay_start)
    # Both factors are in [0, base_lr]; the product form keeps them composable.
    return min(warm, decay)


def l1_coeff_at_step(step: int, target: float, warmup_steps: int) -> float:
    """Ramp the L1 coefficient linearly from zero so features can form first.

    Starting with the full penalty kills a large fraction of features in the
    first few hundred steps; ramping it is the standard fix.
    """
    if warmup_steps <= 0:
        return target
    return target * min(step / warmup_steps, 1.0)
