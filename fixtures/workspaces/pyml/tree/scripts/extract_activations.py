"""Pre-train the host transformer on the synthetic corpus and cache activations.

Usage:
    python scripts/extract_activations.py --config configs/base.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

# Allow running straight from a checkout without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sparselab.config import load_config  # noqa: E402
from sparselab.data.activations import ActivationShardWriter  # noqa: E402
from sparselab.data.corpus import SyntheticCorpus  # noqa: E402
from sparselab.models.transformer import TinyTransformer, train_language_model  # noqa: E402
from sparselab.utils import ensure_dir, get_device, human_count, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Command-line flags."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--lm-steps", type=int, default=3000, help="pre-training steps for the host model")
    p.add_argument("--lm-batch", type=int, default=64)
    p.add_argument("--checkpoint", default="runs/transformer.pt")
    p.add_argument("--extract-batch", type=int, default=256, help="sequences per extraction batch")
    return p.parse_args()


def main() -> int:
    """Train (or load) the transformer, then write activation shards."""
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    device = get_device(cfg.train.device)

    corpus = SyntheticCorpus(cfg.transformer.vocab_size, cfg.transformer.max_seq_len, seed=cfg.seed)
    model = TinyTransformer(cfg.transformer)

    ckpt = Path(args.checkpoint)
    if ckpt.is_file():
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        print(f"loaded host model from {ckpt}")
    else:
        loss = train_language_model(model, corpus.batch, args.lm_steps, args.lm_batch,
                                    device=str(device))
        ensure_dir(ckpt.parent)
        torch.save(model.state_dict(), ckpt)
        print(f"trained host model for {args.lm_steps} steps, final loss {loss:.3f}")

    model.to(device).eval()
    writer = ActivationShardWriter(cfg.data.shard_dir, cfg.sae.d_in)
    # Use a fresh corpus seed so cached activations are not the pre-training data.
    extract_corpus = SyntheticCorpus(cfg.transformer.vocab_size, cfg.transformer.max_seq_len,
                                     seed=cfg.data.seed + 1)

    rows = 0
    while rows < cfg.data.n_tokens:
        tokens, valid = extract_corpus.batch(args.extract_batch)
        acts = model.collect_activations(tokens.to(device), valid.to(device))
        writer.add(acts)
        rows += acts.shape[0]
        if (rows // acts.shape[0]) % 200 == 0:
            print(f"extracted {human_count(rows)} tokens")
    writer.close()
    print(f"wrote {writer.n_shards} shards, {human_count(writer.n_rows)} rows to {cfg.data.shard_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
