"""
Project-wide configuration.

Centralises all filesystem paths, broker names, and reproducibility settings
so the pipeline runs identically on any machine.

Override any default by setting the corresponding environment variable in
your shell or ``.env`` file. Example::

    export PTP_DATA_DIR=/mnt/quant/trading_data
    export PTP_SEED=1337

The data layout under ``DATA_DIR`` is::

    <DATA_DIR>/
        broker_data/<broker>/<SYMBOL><TF>.csv         # raw OHLCV
        processed_data/<broker>/                       # NumPy arrays + JSON
        models/<run_id>.pth                            # serialised PyTorch weights
        analysis/<broker>/                             # figures from step 1
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = Path(os.environ.get("PTP_DATA_DIR", PROJECT_ROOT / "data"))

BROKER_DATA_DIR: Path = DATA_DIR / "broker_data"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed_data"
MODELS_DIR: Path = DATA_DIR / "models"
ANALYSIS_DIR: Path = DATA_DIR / "analysis"
ASSET_CONFIGS_DIR: Path = PROJECT_ROOT / "asset_configs"


def processed_dir(broker: str) -> Path:
    """Return the broker-specific processed-data directory, creating it on demand."""
    p = PROCESSED_DATA_DIR / broker
    p.mkdir(parents=True, exist_ok=True)
    return p


def analysis_dir(broker: str) -> Path:
    """Return the broker-specific analysis output directory, creating it on demand."""
    p = ANALYSIS_DIR / broker
    p.mkdir(parents=True, exist_ok=True)
    return p


def models_dir() -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return MODELS_DIR


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #

SEED: int = int(os.environ.get("PTP_SEED", "42"))


def set_global_seed(seed: int | None = None) -> int:
    """Seed Python, NumPy and PyTorch so model training is reproducible."""
    import random

    import numpy as np

    s = seed if seed is not None else SEED
    random.seed(s)
    np.random.seed(s)
    try:
        import torch

        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
    except ImportError:  # torch optional in some entry points
        pass
    return s


# --------------------------------------------------------------------------- #
# External services
# --------------------------------------------------------------------------- #

DEFAULT_BROKER: str = os.environ.get("PTP_BROKER", "tickmill")
WANDB_ENTITY: str | None = os.environ.get("WANDB_ENTITY")
WANDB_API_KEY: str | None = os.environ.get("WANDB_API_KEY")


def wandb_login() -> None:
    """Authenticate W&B using the ``WANDB_API_KEY`` env var (no-op if missing).

    Never hard-code API keys; this helper exists so individual scripts don't
    have to repeat the os.environ lookup.
    """
    if not WANDB_API_KEY:
        return
    import wandb

    wandb.login(key=WANDB_API_KEY)
