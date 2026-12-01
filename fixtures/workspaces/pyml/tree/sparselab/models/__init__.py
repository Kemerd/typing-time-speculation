"""Model layer: the host transformer and the autoencoder variants."""

from sparselab.models.sae import (  # noqa: F401
    GatedSAE,
    ReLUSAE,
    SAEOutput,
    TopKSAE,
    build_sae,
)
from sparselab.models.transformer import HOOK_LAYER, TinyTransformer  # noqa: F401
