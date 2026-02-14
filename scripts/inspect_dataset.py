#!/usr/bin/env python3
"""
Inspect a Hugging Face dataset's metadata without downloading data.

Queries the Hub for available configurations, splits, feature schemas,
and row counts.

Usage:
    python scripts/inspect_dataset.py --dataset squad
    python scripts/inspect_dataset.py --dataset nyu-mll/glue --config sst2
    python scripts/inspect_dataset.py --dataset squad --verbose
"""

import argparse
import json
import logging
import sys

from src.inspection.inspector import DatasetInspector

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
        help="Hub dataset ID or local path (e.g. 'squad', 'nyu-mll/glue').",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Configuration / subset name to inspect.",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Hugging Face Hub token for private datasets.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Git revision (branch, tag, or commit SHA).",
    )
    parser.add_argument(
        "--json-output",
        action="store_true",
        help="Print the summary as JSON instead of human-readable text.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    inspector = DatasetInspector(
        args.dataset, token=args.token, revision=args.revision
    )

    # --- Configurations ---
    configs = inspector.config_names()
    target_config = args.config

    if not args.json_output:
        print(f"\nDataset: {args.dataset}")
        print(f"Available configurations: {configs}")
        print()

    # --- Splits ---
    splits = inspector.split_names(config_name=target_config)
    if not args.json_output:
        print(f"Splits (config={target_config or 'default'}): {splits}")

    # --- Summary ---
    summary = inspector.summary(config_name=target_config)

    if args.json_output:
        print(json.dumps(summary, indent=2, default=str))
    else:
        print()
        print("Features:")
        for name, ftype in summary["features"].items():
            print(f"  {name}: {ftype}")
        print()
        if summary["num_rows"]:
            print("Row counts:")
            for split_name, count in summary["num_rows"].items():
                print(f"  {split_name}: {count:,}")
        if summary["description"]:
            print(f"\nDescription: {summary['description']}...")

    logger.info("Inspection complete.")


if __name__ == "__main__":
    main()
