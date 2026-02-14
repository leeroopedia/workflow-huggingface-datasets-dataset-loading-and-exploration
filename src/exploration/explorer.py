"""
Dataset exploration — access, slice, and summarize loaded datasets.

Provides convenience methods on top of a ``Dataset`` or ``DatasetDict``
to quickly inspect rows, features, statistics, and convert to pandas.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Union

import datasets
from datasets import Dataset, DatasetDict

logger = logging.getLogger(__name__)


class DatasetExplorer:
    """Convenience wrapper for exploring a loaded Hugging Face Dataset.

    Example::

        from datasets import load_dataset
        ds = load_dataset("squad", split="train")
        explorer = DatasetExplorer(ds)

        explorer.print_info()
        explorer.head(5)
        df = explorer.to_dataframe(n=100)
    """

    def __init__(self, dataset: Union[Dataset, DatasetDict]) -> None:
        self._ds = dataset

    @property
    def dataset(self) -> Union[Dataset, DatasetDict]:
        """Return the underlying ``Dataset`` or ``DatasetDict``."""
        return self._ds

    # ------------------------------------------------------------------
    # Schema inspection
    # ------------------------------------------------------------------

    def features(self, split: Optional[str] = None) -> dict[str, Any]:
        """Return the feature schema as a plain dict.

        Args:
            split: If the underlying object is a ``DatasetDict``, select
                this split.  Ignored for a single ``Dataset``.

        Returns:
            Dictionary mapping column names to feature type descriptions.
        """
        ds = self._resolve_split(split)
        return {name: str(ftype) for name, ftype in ds.features.items()}

    def column_names(self, split: Optional[str] = None) -> list[str]:
        """Return column names.

        Args:
            split: Split to select for ``DatasetDict``.
        """
        ds = self._resolve_split(split)
        return ds.column_names

    def num_rows(self, split: Optional[str] = None) -> Union[int, dict[str, int]]:
        """Return the number of rows.

        For a ``DatasetDict``, returns a dict mapping split → row count
        unless ``split`` is specified.
        """
        if isinstance(self._ds, DatasetDict) and split is None:
            return {name: s.num_rows for name, s in self._ds.items()}
        ds = self._resolve_split(split)
        return ds.num_rows

    def shape(self, split: Optional[str] = None) -> tuple[int, int]:
        """Return ``(num_rows, num_columns)`` for a single split."""
        ds = self._resolve_split(split)
        return (ds.num_rows, len(ds.column_names))

    # ------------------------------------------------------------------
    # Data access
    # ------------------------------------------------------------------

    def head(
        self,
        n: int = 5,
        split: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Return the first *n* examples as a list of dicts.

        Args:
            n: Number of examples.
            split: Split to select for ``DatasetDict``.

        Returns:
            List of example dicts.
        """
        ds = self._resolve_split(split)
        n = min(n, ds.num_rows)
        return [ds[i] for i in range(n)]

    def sample(
        self,
        n: int = 5,
        seed: int = 42,
        split: Optional[str] = None,
    ) -> Dataset:
        """Return a random sample of *n* rows as a new ``Dataset``.

        Args:
            n: Number of examples to sample.
            seed: Random seed for reproducibility.
            split: Split to select for ``DatasetDict``.

        Returns:
            A ``Dataset`` containing the sampled rows.
        """
        ds = self._resolve_split(split)
        n = min(n, ds.num_rows)
        shuffled = ds.shuffle(seed=seed)
        return shuffled.select(range(n))

    def get_row(
        self,
        index: int,
        split: Optional[str] = None,
    ) -> dict[str, Any]:
        """Return a single row by index.

        Args:
            index: Zero-based row index.
            split: Split to select for ``DatasetDict``.

        Returns:
            Dict mapping column names to values for that row.
        """
        ds = self._resolve_split(split)
        return ds[index]

    def get_column(
        self,
        column: str,
        split: Optional[str] = None,
    ) -> list[Any]:
        """Return all values for a single column.

        Args:
            column: Column name.
            split: Split to select for ``DatasetDict``.

        Returns:
            List of column values.
        """
        ds = self._resolve_split(split)
        return ds[column]

    def slice(
        self,
        start: int,
        stop: int,
        split: Optional[str] = None,
    ) -> dict[str, list[Any]]:
        """Return a slice of rows ``[start:stop]``.

        Args:
            start: Start index (inclusive).
            stop: Stop index (exclusive).
            split: Split to select for ``DatasetDict``.

        Returns:
            Dict mapping column names to lists of values.
        """
        ds = self._resolve_split(split)
        return ds[start:stop]

    # ------------------------------------------------------------------
    # Conversion
    # ------------------------------------------------------------------

    def to_dataframe(
        self,
        n: Optional[int] = None,
        split: Optional[str] = None,
    ):
        """Convert the dataset (or first *n* rows) to a ``pandas.DataFrame``.

        Args:
            n: Number of rows to convert.  ``None`` converts all.
            split: Split to select for ``DatasetDict``.

        Returns:
            A ``pandas.DataFrame``.
        """
        ds = self._resolve_split(split)
        if n is not None:
            ds = ds.select(range(min(n, ds.num_rows)))
        return ds.to_pandas()

    # ------------------------------------------------------------------
    # Summary / printing
    # ------------------------------------------------------------------

    def print_info(self, split: Optional[str] = None) -> None:
        """Print a human-readable summary of the dataset to stdout."""
        if isinstance(self._ds, DatasetDict) and split is None:
            print(f"DatasetDict with {len(self._ds)} split(s):")
            for name, s in self._ds.items():
                print(f"  {name}: {s.num_rows} rows, {len(s.column_names)} columns")
            # Use first split for feature listing
            first = next(iter(self._ds.values()))
            print(f"\nFeatures ({len(first.features)}):")
            for fname, ftype in first.features.items():
                print(f"  {fname}: {ftype}")
        else:
            ds = self._resolve_split(split)
            print(f"Dataset: {ds.num_rows} rows, {len(ds.column_names)} columns")
            print(f"\nFeatures ({len(ds.features)}):")
            for fname, ftype in ds.features.items():
                print(f"  {fname}: {ftype}")

    def info(self, split: Optional[str] = None) -> dict[str, Any]:
        """Return a summary dict.

        Keys: ``num_rows``, ``num_columns``, ``columns``, ``features``.
        """
        ds = self._resolve_split(split)
        return {
            "num_rows": ds.num_rows,
            "num_columns": len(ds.column_names),
            "columns": ds.column_names,
            "features": {k: str(v) for k, v in ds.features.items()},
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _resolve_split(self, split: Optional[str] = None) -> Dataset:
        """Resolve a split from a ``DatasetDict`` or return the ``Dataset``."""
        if isinstance(self._ds, Dataset):
            return self._ds
        if isinstance(self._ds, DatasetDict):
            if split is not None:
                if split not in self._ds:
                    available = list(self._ds.keys())
                    raise KeyError(
                        f"Split '{split}' not found. Available: {available}"
                    )
                return self._ds[split]
            # Default: return first split
            first_name = next(iter(self._ds))
            logger.debug("No split specified; defaulting to '%s'", first_name)
            return self._ds[first_name]
        raise TypeError(f"Unsupported dataset type: {type(self._ds)}")
