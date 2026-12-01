# ENSF 519 Final Project

## Development setup

The project uses [uv](https://docs.astral.sh/uv/) to manage Python and dependencies. The same setup works in WSL Ubuntu and Apple silicon macOS; both use Bash-compatible commands below. The project requires Python 3.14, which uv can install for you. Intel Macs are not supported by the current PyTorch wheel setup.

### 1. Install uv

If uv is not already installed, run this in a terminal:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Restart the terminal if needed so `uv` is on your `PATH`.

### 2. Create and install the project environment

From the project directory (the directory containing `pyproject.toml`), run:

```bash
uv python install 3.14
uv sync --all-groups
```

`uv sync` creates `.venv` and installs the project dependencies, including the Jupyter tools. The committed `uv.lock` keeps dependency versions consistent across machines.

To activate the environment in a terminal:

```bash
source .venv/bin/activate
```

Run `deactivate` to leave it. Alternatively, prefix commands with `uv run` and skip activation, for example:

```bash
uv run python --version
uv run jupyter lab
```

### 3. Use the environment in VS Code

Open the project folder in VS Code in the intended environment: use a WSL-connected VS Code window for WSL Ubuntu, or a regular VS Code window on macOS. In the notebook, select the Python interpreter in the project's `.venv` as its kernel. If it is not listed, run `uv sync --all-groups` from the project directory, then reload the window.

### Dataset setup

Run all cells in [00_dataset_setup.ipynb](./00_dataset_setup.ipynb) to download, split, tokenize, and save the dataset. Processed data is stored at:

```text
data/processed/genz-to-english-tokenized/
```

This location is relative to the project root and is git-ignored, so generated dataset files are not committed. The initial download and tokenization can take time and require substantial disk space.