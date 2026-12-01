"""Data layer: synthetic corpus and sharded activation storage."""

from sparselab.data.activations import (  # noqa: F401
    SHARD_SIZE,
    ActivationShardWriter,
    ShardedActivations,
    batch_iterator,
)
from sparselab.data.corpus import PAD_ID, SyntheticCorpus  # noqa: F401
