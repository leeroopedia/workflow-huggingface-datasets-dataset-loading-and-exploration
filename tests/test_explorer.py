"""Tests for the DatasetExplorer class.

These tests create small in-memory datasets to avoid network calls.
"""

import pytest
from datasets import Dataset

from src.exploration.explorer import DatasetExplorer


@pytest.fixture
def sample_dataset() -> Dataset:
    """Create a small in-memory dataset for testing."""
    return Dataset.from_dict(
        {
            "text": [f"example {i}" for i in range(20)],
            "label": [i % 2 for i in range(20)],
        }
    )


def test_features(sample_dataset: Dataset) -> None:
    explorer = DatasetExplorer(sample_dataset)
    feats = explorer.features()
    assert "text" in feats
    assert "label" in feats


def test_column_names(sample_dataset: Dataset) -> None:
    explorer = DatasetExplorer(sample_dataset)
    assert explorer.column_names() == ["text", "label"]


def test_num_rows(sample_dataset: Dataset) -> None:
    explorer = DatasetExplorer(sample_dataset)
    assert explorer.num_rows() == 20


def test_shape(sample_dataset: Dataset) -> None:
    explorer = DatasetExplorer(sample_dataset)
    assert explorer.shape() == (20, 2)


def test_head(sample_dataset: Dataset) -> None:
    explorer = DatasetExplorer(sample_dataset)
    rows = explorer.head(3)
    assert len(rows) == 3
    assert rows[0]["text"] == "example 0"


def test_get_row(sample_dataset: Dataset) -> None:
    explorer = DatasetExplorer(sample_dataset)
    row = explorer.get_row(5)
    assert row["text"] == "example 5"


def test_get_column(sample_dataset: Dataset) -> None:
    explorer = DatasetExplorer(sample_dataset)
    labels = explorer.get_column("label")
    assert len(labels) == 20


def test_slice(sample_dataset: Dataset) -> None:
    explorer = DatasetExplorer(sample_dataset)
    sliced = explorer.slice(2, 5)
    assert len(sliced["text"]) == 3


def test_sample(sample_dataset: Dataset) -> None:
    explorer = DatasetExplorer(sample_dataset)
    sampled = explorer.sample(n=5, seed=42)
    assert sampled.num_rows == 5


def test_to_dataframe(sample_dataset: Dataset) -> None:
    explorer = DatasetExplorer(sample_dataset)
    df = explorer.to_dataframe(n=10)
    assert len(df) == 10
    assert list(df.columns) == ["text", "label"]


def test_info(sample_dataset: Dataset) -> None:
    explorer = DatasetExplorer(sample_dataset)
    summary = explorer.info()
    assert summary["num_rows"] == 20
    assert summary["num_columns"] == 2
