#!/usr/bin/env python3
"""
Example: advanced inspection of a multi-config dataset.

Demonstrates inspecting a dataset with multiple configurations (subsets)
such as GLUE, which has sst2, mrpc, qqp, etc.
"""

import json

from src.inspection.inspector import DatasetInspector


def main() -> None:
    # GLUE benchmark has many configurations
    dataset_name = "nyu-mll/glue"

    inspector = DatasetInspector(dataset_name)

    configs = inspector.config_names()
    print(f"Dataset: {dataset_name}")
    print(f"Configurations ({len(configs)}): {configs}")
    print()

    # Inspect a specific config
    for config in configs[:3]:  # Just first 3 for brevity
        print(f"--- Config: {config} ---")
        summary = inspector.summary(config_name=config)
        print(f"  Splits: {summary['splits']}")
        print(f"  Features: {summary['features']}")
        print(f"  Row counts: {summary['num_rows']}")
        print()

    # Get detailed info for one config
    info = inspector.config_info(config_name="sst2")
    print("Detailed info for 'sst2':")
    print(f"  Description: {(info.description or '')[:150]}...")
    print(f"  Features: {info.features}")
    if info.splits:
        for split_name, split_info in info.splits.items():
            print(f"  Split '{split_name}': {split_info.num_examples:,} examples")

    # Get builder info
    builder = inspector.builder(config_name="sst2")
    print(f"\n  Builder class: {type(builder).__name__}")
    print(f"  Builder config name: {builder.config.name}")


if __name__ == "__main__":
    main()
