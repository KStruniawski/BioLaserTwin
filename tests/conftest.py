"""Pytest session configuration for deterministic, thread-bounded execution."""

import torch


def pytest_configure() -> None:
    """Pin PyTorch intra-op threads to 1 to avoid CI thread oversubscription."""
    torch.set_num_threads(1)
