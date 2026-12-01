# Dead-feature notes

Working notes, newest first.

## 2026-11-30: padding was hiding dead features

`accumulate_activity` in `sparselab/metrics.py` accepted a `valid_mask` but
never applied it. In end-to-end evaluation (`evaluate_on_tokens`) the padding
positions are kept, and a handful of features fire only on the residual stream
of padding tokens. They looked alive. After the fix the dead rate of
`topk_16k_k32` moved from 0.004 to 0.006, and the other runs moved by less than
0.003. The tables in `2026-11-sweep.md` use the corrected numbers.

## 2026-11-24: why the resampling window is 2500 steps

With a window of 1000 steps, features that are merely rare (they fire once every
few thousand tokens) were resampled and lost. At 2500 steps the number of
resampled features at the first event fell from 410 to 142 for `topk_16k_k32`,
and final explained variance did not change. We kept 2500.

## 2026-11-22: top-k auxiliary loss

The auxiliary loss uses `AUX_DEAD_STEPS = 1000` in `sparselab/models/sae.py`,
a shorter horizon than resampling, because it only asks dead features to explain
the residual and does not move them.

## Open questions

* Does resampling help once the auxiliary loss is on? A run with
  `resample_every: 0` is queued.
* Are the padding-only features worth keeping as a "position" probe?
