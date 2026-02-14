#!/usr/bin/env python3
"""
Run the full Dataset Loading and Exploration workflow end-to-end.

Executes all six steps sequentially:
  1. Inspect configurations and splits
  2. Configure loading parameters
  3. Resolve dataset module (via load_dataset_builder)
  4. Download and prepare data
  5. Construct the Dataset object
  6. Explore the loaded dataset

Usage:
    python scripts/run_workflow.py --dataset squad --split train
    python scripts/run_workflow.py --dataset nyu-mll/glue --config sst2 --split validation
    python scripts/run_workflow.py --dataset cornell-movie-review-data/rotten_tomatoes --split train --head 5
"""

import argparse
import logging
import sys

from src.config.settings import LoadingConfig
from src.exploration.explorer import DatasetExplorer
from src.inspection.inspector import DatasetInspector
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
    parser.add_argument("--dataset", required=True, help="Hub dataset ID or local path.")
    parser.add_argument("--config", default=None, help="Configuration / subset name.")
    parser.add_argument("--split", default=None, help="Split to load.")
    parser.add_argument("--cache-dir", default=None, help="Cache directory.")
    parser.add_argument("--token", default=None, help="Hub authentication token.")
    parser.add_argument("--head", type=int, default=3, help="Number of example rows to show.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # ── Step 1: Inspect Configurations and Splits ──────────────────────
    print("=" * 70)
    print("STEP 1: Inspect Configurations and Splits")
    print("=" * 70)

    inspector = DatasetInspector(args.dataset, token=args.token)
    configs = inspector.config_names()
    print(f"  Configurations: {configs}")

    target_config = args.config
    splits = inspector.split_names(config_name=target_config)
    print(f"  Splits (config={target_config or 'default'}): {splits}")

    info = inspector.config_info(config_name=target_config)
    print(f"  Features: {list((info.features or {}).keys())}")
    print()

    # ── Step 2: Configure Loading Parameters ───────────────────────────
    print("=" * 70)
    print("STEP 2: Configure Loading Parameters")
    print("=" * 70)

    cfg = LoadingConfig(
        dataset_path=args.dataset,
        config_name=target_config,
        split=args.split,
        cache_dir=args.cache_dir,
        token=args.token,
    )
    cfg.validate()
    print(f"  Path:    {cfg.dataset_path}")
    print(f"  Config:  {cfg.config_name}")
    print(f"  Split:   {cfg.split}")
    print(f"  Cache:   {cfg.cache_dir or '(default)'}")
    print()

    # ── Step 3: Resolve Dataset Module ─────────────────────────────────
    print("=" * 70)
    print("STEP 3: Resolve Dataset Module")
    print("=" * 70)

    loader = DatasetLoader(config=cfg)
    builder = loader.load_builder()
    print(f"  Builder class: {type(builder).__name__}")
    print(f"  Builder config: {builder.config.name if builder.config else 'N/A'}")
    print()

    # ── Step 4 & 5: Download, Prepare, and Construct Dataset ───────────
    print("=" * 70)
    print("STEP 4-5: Download, Prepare, and Construct Dataset")
    print("=" * 70)

    ds = loader.load()
    from datasets import Dataset, DatasetDict

    if isinstance(ds, DatasetDict):
        print(f"  Result: DatasetDict with {len(ds)} split(s)")
        for name, split_ds in ds.items():
            print(f"    {name}: {split_ds.num_rows:,} rows")
    elif isinstance(ds, Dataset):
        print(f"  Result: Dataset with {ds.num_rows:,} rows, {len(ds.column_names)} columns")
    print()

    # ── Step 6: Explore the Dataset ────────────────────────────────────
    print("=" * 70)
    print("STEP 6: Explore the Dataset")
    print("=" * 70)

    explorer = DatasetExplorer(ds)
    explorer.print_info()
    print()

    head_rows = explorer.head(n=args.head)
    print(f"First {args.head} example(s):")
    for i, row in enumerate(head_rows):
        text = str(row)
        if len(text) > 200:
            text = text[:200] + "..."
        print(f"  [{i}] {text}")
    print()

    # Pandas preview
    df = explorer.to_dataframe(n=5)
    print("Pandas preview (5 rows):")
    print(df.to_string(max_colwidth=60))
    print()

    print("=" * 70)
    print("Workflow complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
