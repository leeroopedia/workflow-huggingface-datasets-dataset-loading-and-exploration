"""
Dataset loader — download, prepare, and construct Dataset objects.

Orchestrates the ``datasets`` library loading pipeline:

1. Resolve the dataset module (Hub, local, or packaged builder).
2. Download and prepare Arrow-backed data files.
3. Construct and return a ``Dataset`` or ``DatasetDict``.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Union

from datasets import (
    Dataset,
    DatasetDict,
    IterableDataset,
    IterableDatasetDict,
    load_dataset,
    load_dataset_builder,
)

from ..config.settings import LoadingConfig

logger = logging.getLogger(__name__)

DatasetType = Union[Dataset, DatasetDict, IterableDataset, IterableDatasetDict]


class DatasetLoader:
    """High-level loader that wraps ``datasets.load_dataset``.

    Accepts either a :class:`LoadingConfig` or individual parameters.

    Example::

        loader = DatasetLoader()
        ds = loader.load("squad", split="train")
        print(len(ds))
    """

    def __init__(self, config: Optional[LoadingConfig] = None) -> None:
        self.config = config or LoadingConfig()

    # ------------------------------------------------------------------
    # Core loading
    # ------------------------------------------------------------------

    def load(
        self,
        path: Optional[str] = None,
        *,
        config_name: Optional[str] = None,
        split: Optional[str] = None,
        cache_dir: Optional[str] = None,
        token: Optional[Union[str, bool]] = None,
        revision: Optional[str] = None,
        num_proc: Optional[int] = None,
        streaming: Optional[bool] = None,
        data_files: Optional[Union[str, list[str], dict[str, Union[str, list[str]]]]] = None,
        data_dir: Optional[str] = None,
        keep_in_memory: Optional[bool] = None,
        **kwargs: Any,
    ) -> DatasetType:
        """Load a dataset from the Hugging Face Hub or local files.

        Parameters given here override values in ``self.config``.

        Args:
            path: Hub dataset ID or local path.  Falls back to
                ``self.config.dataset_path``.
            config_name: Configuration (subset) name.
            split: Split to load (``None`` → all splits).
            cache_dir: Override cache directory.
            token: Hub authentication token.
            revision: Git revision on the Hub.
            num_proc: Parallel processes for download/generation.
            streaming: Stream data instead of downloading.
            data_files: Explicit file paths / globs.
            data_dir: Sub-directory in the dataset repo.
            keep_in_memory: Force in-memory loading.
            **kwargs: Extra builder keyword arguments.

        Returns:
            A ``Dataset``, ``DatasetDict``, ``IterableDataset``, or
            ``IterableDatasetDict``.

        Raises:
            ValueError: If no ``path`` is provided and ``config.dataset_path``
                is empty.
        """
        effective_path = path or self.config.dataset_path
        if not effective_path:
            raise ValueError(
                "No dataset path provided. Pass `path` or set config.dataset_path."
            )

        effective_streaming = (
            streaming if streaming is not None else self.config.streaming
        )
        effective_num_proc = num_proc if num_proc is not None else self.config.num_proc
        effective_cache_dir = cache_dir or self.config.cache_dir
        effective_token = token if token is not None else self.config.token
        effective_revision = revision or self.config.revision
        effective_split = split or self.config.split
        effective_config = config_name or self.config.config_name
        effective_data_files = data_files or self.config.data_files
        effective_data_dir = data_dir or self.config.data_dir
        effective_keep = (
            keep_in_memory if keep_in_memory is not None else self.config.keep_in_memory
        )

        merged_kwargs = {**self.config.extra_kwargs, **kwargs}

        logger.info(
            "Loading dataset '%s' (config=%s, split=%s, streaming=%s)",
            effective_path,
            effective_config,
            effective_split,
            effective_streaming,
        )

        ds = load_dataset(
            effective_path,
            name=effective_config,
            split=effective_split,
            cache_dir=effective_cache_dir,
            token=effective_token,
            revision=effective_revision,
            num_proc=effective_num_proc,
            streaming=effective_streaming,
            data_files=effective_data_files,
            data_dir=effective_data_dir,
            keep_in_memory=effective_keep,
            **merged_kwargs,
        )

        if isinstance(ds, (Dataset, DatasetDict)):
            _log_dataset_summary(ds)

        return ds

    def load_builder(
        self,
        path: Optional[str] = None,
        *,
        config_name: Optional[str] = None,
        cache_dir: Optional[str] = None,
        **kwargs: Any,
    ):
        """Return a ``DatasetBuilder`` without downloading data.

        Useful for inspecting the resolved module, default config, and
        data file patterns before committing to a full download.

        Returns:
            A ``DatasetBuilder`` instance.
        """
        effective_path = path or self.config.dataset_path
        if not effective_path:
            raise ValueError("No dataset path provided.")
        return load_dataset_builder(
            effective_path,
            name=config_name or self.config.config_name,
            cache_dir=cache_dir or self.config.cache_dir,
            token=self.config.token,
            revision=self.config.revision,
            **kwargs,
        )


def _log_dataset_summary(ds: Union[Dataset, DatasetDict]) -> None:
    """Log a brief summary of the loaded dataset."""
    if isinstance(ds, DatasetDict):
        for split_name, split_ds in ds.items():
            logger.info(
                "  Split '%s': %d rows, %d columns",
                split_name,
                split_ds.num_rows,
                len(split_ds.column_names),
            )
    elif isinstance(ds, Dataset):
        logger.info(
            "  Loaded %d rows, %d columns",
            ds.num_rows,
            len(ds.column_names),
        )
