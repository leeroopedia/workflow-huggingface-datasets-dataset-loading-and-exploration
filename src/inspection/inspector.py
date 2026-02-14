"""
Dataset inspection — query configurations, splits, and metadata.

This module wraps the ``datasets`` library inspection APIs to let you
discover what a dataset contains *before* downloading the full data.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Union

from datasets import (
    get_dataset_config_info,
    get_dataset_config_names,
    get_dataset_split_names,
    load_dataset_builder,
)
from datasets import DatasetInfo

logger = logging.getLogger(__name__)


class DatasetInspector:
    """Lightweight metadata inspector for Hugging Face datasets.

    Example::

        inspector = DatasetInspector("squad")
        print(inspector.config_names())
        print(inspector.split_names())
        info = inspector.config_info()
        print(info.features)
    """

    def __init__(
        self,
        path: str,
        *,
        token: Optional[Union[str, bool]] = None,
        revision: Optional[str] = None,
    ) -> None:
        self.path = path
        self.token = token
        self.revision = revision

    # ------------------------------------------------------------------
    # Step 1 helpers
    # ------------------------------------------------------------------

    def config_names(self) -> list[str]:
        """Return the list of available configuration (subset) names.

        Returns:
            List of configuration name strings.
        """
        logger.info("Fetching config names for '%s'", self.path)
        names = get_dataset_config_names(
            self.path, revision=self.revision, token=self.token
        )
        logger.info("Found %d config(s): %s", len(names), names)
        return names

    def split_names(self, config_name: Optional[str] = None) -> list[str]:
        """Return available split names for a given configuration.

        Args:
            config_name: Configuration to query.  If ``None``, uses the
                first available configuration.

        Returns:
            List of split name strings (e.g. ``["train", "test"]``).
        """
        logger.info(
            "Fetching split names for '%s' config=%s", self.path, config_name
        )
        splits = get_dataset_split_names(
            self.path,
            config_name=config_name,
            revision=self.revision,
            token=self.token,
        )
        logger.info("Found %d split(s): %s", len(splits), splits)
        return splits

    def config_info(self, config_name: Optional[str] = None) -> DatasetInfo:
        """Return rich metadata for a configuration.

        The returned ``DatasetInfo`` includes feature schemas, dataset
        description, download size, number of examples per split, and more.

        Args:
            config_name: Configuration to inspect.

        Returns:
            A ``DatasetInfo`` instance.
        """
        logger.info(
            "Fetching config info for '%s' config=%s", self.path, config_name
        )
        info = get_dataset_config_info(
            self.path,
            config_name=config_name,
            revision=self.revision,
            token=self.token,
        )
        logger.info("Dataset description length: %d chars", len(info.description or ""))
        return info

    def builder(
        self,
        config_name: Optional[str] = None,
        cache_dir: Optional[str] = None,
        **kwargs: Any,
    ):
        """Return a configured ``DatasetBuilder`` without downloading data.

        This is useful for inspecting the builder class, its default
        config, and the file-format module that was resolved.

        Args:
            config_name: Configuration name.
            cache_dir: Cache directory override.
            **kwargs: Extra builder keyword arguments.

        Returns:
            A ``DatasetBuilder`` instance.
        """
        logger.info("Loading builder for '%s' config=%s", self.path, config_name)
        return load_dataset_builder(
            self.path,
            name=config_name,
            cache_dir=cache_dir,
            revision=self.revision,
            token=self.token,
            **kwargs,
        )

    def summary(self, config_name: Optional[str] = None) -> dict[str, Any]:
        """Return a quick summary dict suitable for pretty-printing.

        Keys: ``path``, ``config``, ``splits``, ``features``, ``num_rows``,
        ``description``.
        """
        info = self.config_info(config_name=config_name)
        splits = self.split_names(config_name=config_name)
        num_rows: dict[str, int] = {}
        if info.splits:
            num_rows = {
                name: split_info.num_examples
                for name, split_info in info.splits.items()
            }
        return {
            "path": self.path,
            "config": config_name,
            "splits": splits,
            "features": {k: str(v) for k, v in (info.features or {}).items()},
            "num_rows": num_rows,
            "description": (info.description or "")[:200],
        }
