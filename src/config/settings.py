"""
Default configuration for dataset loading and exploration.

Centralizes parameters such as cache directory, verification mode,
and download settings so they can be shared across workflow steps.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)


@dataclass
class LoadingConfig:
    """Configuration container for the dataset loading workflow.

    Attributes:
        dataset_path: Hub dataset ID (e.g. ``"squad"``) or local path.
        config_name: Dataset configuration / subset name (e.g. ``"plain_text"``).
        split: Which split to load (``"train"``, ``"test"``, etc.).
            ``None`` loads all splits as a ``DatasetDict``.
        cache_dir: Directory for cached downloads and Arrow files.
        token: Hugging Face Hub authentication token.
        revision: Git revision (branch / tag / commit SHA) on the Hub.
        num_proc: Number of processes for download and generation.
        streaming: If ``True``, return an ``IterableDataset`` instead.
        verification_mode: Integrity checks — ``"no_checks"``,
            ``"basic_checks"`` (default), or ``"all_checks"``.
        data_files: Explicit file paths or glob patterns for loading.
        data_dir: Sub-directory inside the dataset repo to load from.
        keep_in_memory: Force in-memory loading. ``None`` uses the library default.
        extra_kwargs: Additional keyword arguments forwarded to the builder.
    """

    dataset_path: str = ""
    config_name: Optional[str] = None
    split: Optional[str] = None
    cache_dir: Optional[str] = None
    token: Optional[Union[str, bool]] = None
    revision: Optional[str] = None
    num_proc: Optional[int] = None
    streaming: bool = False
    verification_mode: Optional[str] = "basic_checks"
    data_files: Optional[Union[str, list[str], dict[str, Union[str, list[str]]]]] = None
    data_dir: Optional[str] = None
    keep_in_memory: Optional[bool] = None
    extra_kwargs: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Raise ``ValueError`` if required fields are missing or inconsistent."""
        if not self.dataset_path:
            raise ValueError(
                "dataset_path must be set to a Hub dataset ID or local path."
            )
        if self.streaming and self.num_proc is not None:
            raise ValueError(
                "Cannot use num_proc with streaming=True. "
                "Use a DataLoader with num_workers instead."
            )
        if self.cache_dir is not None:
            cache = Path(self.cache_dir)
            if cache.exists() and not cache.is_dir():
                raise ValueError(f"cache_dir exists but is not a directory: {self.cache_dir}")

    def __post_init__(self) -> None:
        logger.debug("LoadingConfig created for %s", self.dataset_path)
