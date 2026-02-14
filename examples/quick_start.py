#!/usr/bin/env python3
"""
Quick-start example: load and explore a dataset in a few lines.

This demonstrates the simplest usage of the workflow modules.
"""

from src.exploration.explorer import DatasetExplorer
from src.inspection.inspector import DatasetInspector
from src.loading.loader import DatasetLoader


def main() -> None:
    dataset_name = "cornell-movie-review-data/rotten_tomatoes"

    # Step 1: Inspect metadata
    inspector = DatasetInspector(dataset_name)
    print("Configurations:", inspector.config_names())
    print("Splits:", inspector.split_names())
    print()

    # Steps 2-5: Load the dataset
    loader = DatasetLoader()
    ds = loader.load(dataset_name, split="train")
    print(f"Loaded {ds.num_rows} training examples")
    print()

    # Step 6: Explore
    explorer = DatasetExplorer(ds)
    explorer.print_info()
    print()

    # Show first 3 rows
    for i, row in enumerate(explorer.head(3)):
        label = "positive" if row["label"] == 1 else "negative"
        print(f"[{i}] ({label}) {row['text'][:80]}...")

    print()

    # Convert to pandas
    df = explorer.to_dataframe(n=10)
    print(df)


if __name__ == "__main__":
    main()
