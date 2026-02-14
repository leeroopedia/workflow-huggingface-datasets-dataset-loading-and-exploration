# Dataset Loading and Exploration

> Load datasets from the Hugging Face Hub or local files, inspect their structure, and explore individual examples — all in a few lines of Python.

## Overview

### What is this?

This repository implements a complete workflow for working with the [Hugging Face Datasets](https://github.com/huggingface/datasets) library. It walks through every step from discovering what a dataset contains, downloading and caching data as efficient Arrow tables, to exploring rows and exporting to pandas — covering the most common starting point for any ML data pipeline.

### Why use this?

Working with the `datasets` library involves several distinct steps that interact in specific ways: inspecting metadata, configuring download parameters, resolving the right dataset builder module, preparing cached Arrow files, and finally accessing the data. This workflow organizes these steps into clear, reusable modules so you can quickly load any dataset — whether from the Hub, local CSV/JSON/Parquet files, or custom sources — and start exploring it immediately.

### When to use this?

Use this workflow when you need to:

- Load a public or private dataset from the Hugging Face Hub
- Inspect dataset metadata (configurations, splits, features) before downloading
- Load data from local files (CSV, JSON, Parquet, text, etc.)
- Explore dataset contents: schema, row counts, samples, and pandas export

**Example use cases:**
- Starting a new NLP/CV project and need to explore available datasets
- Loading and previewing a dataset before preprocessing for model training
- Comparing schema and statistics across multiple dataset configurations
- Quickly exporting Hub datasets to CSV or JSON for use in other tools

---

## Quick Start

### Prerequisites

- Python 3.10+
- Internet connection (for Hub datasets; local files work offline)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-datasets-dataset-loading-and-exploration.git
cd workflow-huggingface-datasets-dataset-loading-and-exploration
pip install -r requirements.txt
```

### Basic Usage

```bash
# Inspect a dataset's metadata (no download)
python scripts/inspect_dataset.py --dataset squad

# Load a dataset and print a summary
python scripts/load_dataset.py --dataset squad --split train

# Load and explore interactively
python scripts/explore_dataset.py --dataset squad --split train --head 5

# Run the full 6-step workflow end-to-end
python scripts/run_workflow.py --dataset cornell-movie-review-data/rotten_tomatoes --split train
```

---

## Project Structure

```
workflow-huggingface-datasets-dataset-loading-and-exploration/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py          # LoadingConfig dataclass
│   ├── inspection/
│   │   ├── __init__.py
│   │   └── inspector.py         # DatasetInspector (Step 1)
│   ├── loading/
│   │   ├── __init__.py
│   │   └── loader.py            # DatasetLoader (Steps 2-5)
│   └── exploration/
│       ├── __init__.py
│       └── explorer.py          # DatasetExplorer (Step 6)
├── scripts/
│   ├── inspect_dataset.py       # CLI: inspect metadata
│   ├── load_dataset.py          # CLI: load and summarize
│   ├── explore_dataset.py       # CLI: load and explore
│   └── run_workflow.py          # CLI: full workflow
├── examples/
│   ├── quick_start.py           # Minimal example
│   ├── local_files.py           # Load from local CSV
│   └── advanced_inspection.py   # Multi-config inspection
└── tests/
    ├── __init__.py
    ├── test_config.py           # Unit tests for LoadingConfig
    └── test_explorer.py         # Unit tests for DatasetExplorer
```

**Why this structure?** The workflow has three natural phases — inspection, loading, and exploration — each mapped to its own module under `src/`. Configuration is separated into `src/config/` so loading parameters can be shared and validated independently. The `scripts/` directory provides CLI entry points that compose these modules, while `examples/` shows usage as library code.

---

## Workflow Steps

This workflow follows six steps that mirror the internal pipeline of `datasets.load_dataset`:

| Step | Module | What it does |
|------|--------|-------------|
| 1. Inspect Configurations & Splits | `src/inspection/inspector.py` | Query the Hub for available configs, splits, and feature schemas without downloading data |
| 2. Configure Loading Parameters | `src/config/settings.py` | Set dataset path, split, cache directory, token, and other options |
| 3. Resolve Dataset Module | `src/loading/loader.py` | Determine the right builder (CSV, JSON, Parquet, etc.) via the module factory chain |
| 4. Download & Prepare Data | `src/loading/loader.py` | Download raw files, process them, and write cached Arrow tables |
| 5. Construct Dataset Object | `src/loading/loader.py` | Memory-map the Arrow files into a `Dataset` or `DatasetDict` |
| 6. Explore the Dataset | `src/exploration/explorer.py` | Access rows, inspect features, sample data, convert to pandas |

---

## Configuration

All loading parameters are centralized in the `LoadingConfig` dataclass:

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `dataset_path` | Hub ID (e.g. `"squad"`) or local path | *required* |
| `config_name` | Configuration / subset name | `None` (default config) |
| `split` | Which split to load (`"train"`, `"test"`, etc.) | `None` (all splits) |
| `cache_dir` | Directory for cached downloads | `None` (library default) |
| `token` | Hugging Face Hub authentication token | `None` |
| `revision` | Git revision (branch/tag/SHA) on the Hub | `None` (latest) |
| `num_proc` | Parallel processes for download/generation | `None` (single process) |
| `streaming` | Stream data without downloading | `False` |
| `data_files` | Explicit file paths or globs | `None` |
| `data_dir` | Sub-directory in the dataset repository | `None` |

---

## Detailed Usage

### Inspecting a Dataset

```python
from src.inspection.inspector import DatasetInspector

inspector = DatasetInspector("nyu-mll/glue")

# List all configurations (subsets)
print(inspector.config_names())
# ['cola', 'sst2', 'mrpc', 'qqp', 'stsb', 'mnli', ...]

# List splits for a specific config
print(inspector.split_names(config_name="sst2"))
# ['train', 'validation', 'test']

# Get detailed metadata
info = inspector.config_info(config_name="sst2")
print(info.features)
# {'sentence': Value(dtype='string'), 'label': ClassLabel(num_classes=2, ...)}
```

### Loading a Dataset

```python
from src.loading.loader import DatasetLoader

loader = DatasetLoader()

# From the Hub
ds = loader.load("squad", split="train")

# From local CSV files
ds = loader.load("csv", data_files="data/train.csv", split="train")

# Streaming mode (no download)
ds = loader.load("squad", split="train", streaming=True)
```

### Exploring a Dataset

```python
from src.exploration.explorer import DatasetExplorer

explorer = DatasetExplorer(ds)

# Print schema and row counts
explorer.print_info()

# Access data
first_5 = explorer.head(5)
row_42 = explorer.get_row(42)
titles = explorer.get_column("title")

# Random sample
sample = explorer.sample(n=10, seed=42)

# Convert to pandas
df = explorer.to_dataframe(n=1000)
```

### CLI Scripts

Every script supports `--help` for full option listing:

```bash
# Inspect (no download)
python scripts/inspect_dataset.py --dataset squad --json-output

# Load with specific config
python scripts/load_dataset.py --dataset nyu-mll/glue --config sst2 --split train

# Explore and export
python scripts/explore_dataset.py --dataset squad --split train --to-csv squad_train.csv

# Full workflow
python scripts/run_workflow.py --dataset squad --split train --verbose
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses type hints throughout and follows standard Python conventions. Run a linter with:

```bash
pip install ruff
ruff check src/ scripts/ tests/
```

---

## References

- [Hugging Face Datasets repository](https://github.com/huggingface/datasets)
- [Datasets documentation — Loading](https://huggingface.co/docs/datasets/loading)
- [Datasets documentation — Exploring](https://huggingface.co/docs/datasets/access)
- [Apache Arrow format](https://arrow.apache.org/)

---

## License

This project is released under the Apache License 2.0, consistent with the Hugging Face Datasets library.
