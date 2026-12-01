"""A synthetic token corpus so the whole pipeline runs without downloads.

The generator mixes three simple structures that a tiny transformer can learn
and that leave distinct directions in its residual stream:

* a Zipfian unigram background,
* bigram "phrases" (token a is usually followed by token b),
* copy spans (a short pattern repeated within the sequence).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch

# Token id 0 is padding. Real tokens are 1..vocab_size-1.
PAD_ID = 0


class SyntheticCorpus:
    """Deterministic generator of padded token batches."""

    def __init__(self, vocab_size: int, seq_len: int, seed: int = 0,
                 n_phrases: int = 512, copy_prob: float = 0.15) -> None:
        if vocab_size < 16:
            raise ValueError("vocab_size must be at least 16")
        if seq_len < 8:
            raise ValueError("seq_len must be at least 8")
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.copy_prob = copy_prob
        self.rng = np.random.default_rng(seed)

        # Zipf weights over real tokens (ids 1..V-1).
        ranks = np.arange(1, vocab_size, dtype=np.float64)
        weights = 1.0 / ranks
        self.unigram = weights / weights.sum()

        # Each phrase maps a leading token to a fixed follower. Small vocabularies
        # get proportionally fewer phrases so leads can stay unique.
        n_phrases = min(n_phrases, (vocab_size - 1) // 2)
        leads = self.rng.choice(np.arange(1, vocab_size), size=n_phrases, replace=False)
        followers = self.rng.integers(1, vocab_size, size=n_phrases)
        self.phrases = dict(zip(leads.tolist(), followers.tolist()))

    def _one_sequence(self) -> Tuple[np.ndarray, int]:
        """Generate one sequence and its true (unpadded) length."""
        length = int(self.rng.integers(self.seq_len // 2, self.seq_len + 1))
        toks = np.full(self.seq_len, PAD_ID, dtype=np.int64)
        i = 0
        while i < length:
            roll = self.rng.random()
            if roll < self.copy_prob and i >= 4:
                # Copy span: repeat the previous few tokens.
                span = int(self.rng.integers(2, min(5, i) + 1))
                take = min(span, length - i)
                toks[i:i + take] = toks[i - span:i - span + take]
                i += take
                continue
            tok = int(self.rng.choice(np.arange(1, self.vocab_size), p=self.unigram))
            toks[i] = tok
            i += 1
            # Phrase continuation: emit the follower with high probability.
            if tok in self.phrases and i < length and self.rng.random() < 0.8:
                toks[i] = self.phrases[tok]
                i += 1
        return toks, length

    def batch(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(tokens, valid_mask)`` of shape ``[batch, seq_len]``.

        ``valid_mask`` is True on real tokens and False on padding; metrics use
        it so padding positions never count toward activity statistics.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        rows = [self._one_sequence()[0] for _ in range(batch_size)]
        tokens = torch.from_numpy(np.stack(rows))
        return tokens, tokens != PAD_ID
