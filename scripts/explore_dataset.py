#!/usr/bin/env python3
"""
Load and interactively explore a Hugging Face dataset.

Loads a dataset, then prints schema information, sample rows, basic
statistics, and optionally exports to pandas.

Usage:
    python scripts/explore_dataset.py --dataset squad --split train
    python scripts/explore_dataset.py --dataset squad --split train --head 10
    python scripts/explore_dataset.py --dataset squad --split train --to-csv output.csv
    python scripts/explore_dataset.py --dataset nyu-mll/glue --config sst2 --split validation --sample 5
"""

import argparse
import logging

from datasets import load_dataset

from src.exploration.explorer import DatasetExplorer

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
    parser.add_argument("--split", default=None, help="Split to explore.")
    parser.add_argument("--token", default=None, help="Hub token for private datasets.")
    parser.add_argument("--head", type=int, default=3, help="Number of rows to display (default: 3).")
    parser.add_argument("--sample", type=int, default=None, help="Random sample size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling.")
    parser.add_argument("--row", type=int, default=None, help="Display a specific row by index.")
    parser.add_argument("--column", default=None, help="Print all values for a column.")
    parser.add_argument("--to-csv", default=None, help="Export dataset to a CSV file.")
    parser.add_argument("--to-json", default=None, help="Export dataset to a JSON Lines file.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    logger.info("Loading dataset '%s' (config=%s, split=%s)", args.dataset, args.config, args.split)
    ds = load_dataset(args.dataset, name=args.config, split=args.split, token=args.token)

    explorer = DatasetExplorer(ds)

    # --- Info ---
    print()
    explorer.print_info()
    print()

    # --- Head ---
    if args.head and args.head > 0:
        print(f"First {args.head} example(s):")
        print("-" * 60)
        rows = explorer.head(n=args.head)
        for i, row in enumerate(rows):
            print(f"[{i}] {_truncate_row(row)}")
        print()

    # --- Sample ---
    if args.sample is not None:
        print(f"Random sample of {args.sample} row(s) (seed={args.seed}):")
        print("-" * 60)
        sampled = explorer.sample(n=args.sample, seed=args.seed)
        for i in range(sampled.num_rows):
            print(f"  {_truncate_row(sampled[i])}")
        print()

    # --- Single row ---
    if args.row is not None:
        print(f"Row {args.row}:")
        print("-" * 60)
        print(explorer.get_row(args.row))
        print()

    # --- Single column ---
    if args.column:
        values = explorer.get_column(args.column)
        print(f"Column '{args.column}' ({len(values)} values):")
        preview = values[:10]
        for v in preview:
            print(f"  {v}")
        if len(values) > 10:
            print(f"  ... ({len(values) - 10} more)")
        print()

    # --- Export ---
    if args.to_csv:
        df = explorer.to_dataframe()
        df.to_csv(args.to_csv, index=False)
        print(f"Exported {len(df)} rows to {args.to_csv}")

    if args.to_json:
        df = explorer.to_dataframe()
        df.to_json(args.to_json, orient="records", lines=True)
        print(f"Exported {len(df)} rows to {args.to_json}")

    logger.info("Exploration complete.")


def _truncate_row(row: dict, max_len: int = 120) -> str:
    """Produce a truncated string representation of a row."""
    s = str(row)
    if len(s) > max_len:
        return s[:max_len] + "..."
    return s


if __name__ == "__main__":
    main()
