"""sparselab: sparse autoencoders trained on a small transformer's activations.

The package is split into four layers:

* ``sparselab.data``     - synthetic corpus and sharded activation storage
* ``sparselab.models``   - the host transformer and the autoencoder variants
* ``sparselab.train``    - the training loop plus its schedules and resampling
* ``sparselab.eval``     - reconstruction, L0 and dead-feature metrics
"""

__version__ = "0.3.0"

# Names re-exported so notebooks and scripts can do `from sparselab import ...`.
from sparselab.config import ExperimentConfig, load_config  # noqa: E402
from sparselab.models.sae import build_sae  # noqa: E402

__all__ = ["ExperimentConfig", "load_config", "build_sae", "__version__"]
