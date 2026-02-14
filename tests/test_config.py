"""Tests for the LoadingConfig class."""

import pytest

from src.config.settings import LoadingConfig


def test_default_config() -> None:
    cfg = LoadingConfig()
    assert cfg.dataset_path == ""
    assert cfg.streaming is False
    assert cfg.num_proc is None


def test_validate_empty_path() -> None:
    cfg = LoadingConfig(dataset_path="")
    with pytest.raises(ValueError, match="dataset_path must be set"):
        cfg.validate()


def test_validate_streaming_with_num_proc() -> None:
    cfg = LoadingConfig(
        dataset_path="squad", streaming=True, num_proc=4
    )
    with pytest.raises(ValueError, match="Cannot use num_proc with streaming"):
        cfg.validate()


def test_validate_happy_path() -> None:
    cfg = LoadingConfig(dataset_path="squad", split="train")
    cfg.validate()  # Should not raise
