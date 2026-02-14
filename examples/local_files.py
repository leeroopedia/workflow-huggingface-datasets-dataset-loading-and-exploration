#!/usr/bin/env python3
"""
Example: load a dataset from local CSV or JSON files.

Demonstrates using the loader with ``data_files`` to load local data.
"""

import tempfile
from pathlib import Path

from datasets import Dataset

from src.exploration.explorer import DatasetExplorer
from src.loading.loader import DatasetLoader


def main() -> None:
    # Create a small example CSV file
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "sample.csv"
        csv_path.write_text(
            "text,label\n"
            '"This movie is great!",1\n'
            '"Terrible acting and plot.",0\n'
            '"A masterpiece of cinema.",1\n'
            '"I want my money back.",0\n'
            '"Surprisingly entertaining.",1\n'
        )
        print(f"Created sample CSV at: {csv_path}")

        # Load from local CSV
        loader = DatasetLoader()
        ds = loader.load("csv", data_files=str(csv_path), split="train")

        # Explore
        explorer = DatasetExplorer(ds)
        explorer.print_info()
        print()

        for row in explorer.head(5):
            print(f"  label={row['label']}  text={row['text']}")

        print()
        print("Pandas DataFrame:")
        print(explorer.to_dataframe())


if __name__ == "__main__":
    main()
