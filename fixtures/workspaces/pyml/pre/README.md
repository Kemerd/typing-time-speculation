# sparselab

Sparse autoencoders (SAEs) trained on the residual-stream activations of a small
transformer. Everything runs on a synthetic corpus, so the full pipeline works
offline and on a single GPU, or on CPU for the tests.

## What is in here

| Path | Purpose |
|---|---|
| `sparselab/models/transformer.py` | 4-layer host transformer, hooked after block `HOOK_LAYER` |
| `sparselab/models/sae.py` | ReLU+L1, top-k and gated autoencoders |
| `sparselab/losses.py` | reconstruction, L1, top-k auxiliary and gated losses |
| `sparselab/train.py` | training loop with warmup/decay, resampling and evaluation |
| `sparselab/resample.py` | dead-feature resampling |
| `sparselab/metrics.py`, `sparselab/eval.py` | mse, explained variance, L0, dead-feature rate |
| `configs/*.yaml` | experiment configs; each extends `base.yaml` |
| `scripts/` | extraction, training, sweeps, evaluation, table building |
| `results/` | sweep tables, logs and write-ups |

## Quick start

```bash
pip install -e .[dev]
python scripts/extract_activations.py --config configs/base.yaml
python scripts/train_sae.py --config configs/topk_16k.yaml
pytest
```

## Headline result

First sweep is in `results/2026-11-sweep.md`. Top-k looks promising but the
comparison against ReLU+L1 is not yet at matched sparsity.

## Conventions

* Configs are YAML; a child file lists `extends: base.yaml` and overrides keys.
* Decoder rows are kept at unit norm; the parallel gradient component is removed
  before each optimizer step.
* A feature is "dead" in the tables if it never fires on the validation split.
