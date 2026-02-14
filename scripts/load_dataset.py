#!/usr/bin/env python3
"""
Load a dataset from the Hugging Face Hub or local files.

Downloads, caches, and constructs a Dataset / DatasetDict, then prints
a brief summary.

Usage:
    python scripts/load_dataset.py --dataset squad --split train
    python scripts/load_dataset.py --dataset csv --data-files data/train.csv --split train
    python scripts/load_dataset.py --dataset nyu-mll/glue --config sst2 --split validation
    python scripts/load_dataset.py --dataset squad --streaming
"""

import argparse
import logging

from src.config.settings import LoadingConfig
from src.loading.loader import DatasetLoader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Hub dataset ID or local path.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Dataset configuration / subset name.",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="Split to load (e.g. 'train', 'test'). Omit for all splits.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Cache directory for downloads and Arrow files.",
    )
    parser.add_argument(
        "--data-files",
        nargs="+",
        default=None,
        help="Explicit data file path(s) or glob patterns.",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Sub-directory in the dataset repo.",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Stream data without downloading.",
    )
    parser.add_argument(
        "--num-proc",
        type=int,
        default=None,
        help="Number of parallel processes for downloading.",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Hugging Face Hub token.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Git revision on the Hub.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Build config
    data_files = args.data_files
    if data_files and len(data_files) == 1:
        data_files = data_files[0]

    cfg = LoadingConfig(
        dataset_path=args.dataset,
        config_name=args.config,
        split=args.split,
        cache_dir=args.cache_dir,
        token=args.token,
        revision=args.revision,
        num_proc=args.num_proc,
        streaming=args.streaming,
        data_files=data_files,
        data_dir=args.data_dir,
    )
    cfg.validate()

    loader = DatasetLoader(config=cfg)
    ds = loader.load()

    # Print summary
    from datasets import Dataset, DatasetDict, IterableDataset, IterableDatasetDict

    print()
    if isinstance(ds, DatasetDict):
        print(f"Loaded DatasetDict with {len(ds)} split(s):")
        for name, split_ds in ds.items():
            print(f"  {name}: {split_ds.num_rows:,} rows, columns={split_ds.column_names}")
    elif isinstance(ds, Dataset):
        print(f"Loaded Dataset: {ds.num_rows:,} rows")
        print(f"Columns: {ds.column_names}")
        print(f"Features: {ds.features}")
    elif isinstance(ds, (IterableDataset, IterableDatasetDict)):
        print(f"Loaded streaming dataset: {type(ds).__name__}")
        if isinstance(ds, IterableDataset):
            # Preview first example
            example = next(iter(ds))
            print(f"First example keys: {list(example.keys())}")
    print()
    logger.info("Loading complete.")


if __name__ == "__main__":
    main()
