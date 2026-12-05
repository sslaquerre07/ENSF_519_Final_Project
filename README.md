# ENSF 519 Final Project

## Development setup

The project uses [uv](https://docs.astral.sh/uv/) to manage Python and dependencies. The same setup works in WSL Ubuntu and Apple-silicon macOS; both use Bash-compatible commands below. The project requires Python 3.14, which uv can install for you. Intel Macs are not supported by the current PyTorch wheel setup.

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

Open the project folder in VS Code in the intended environment: use a WSL-connected VS Code window for WSL Ubuntu, or a regular VS Code window on macOS. In the notebook, select the Python interpreter in the project's `.venv` as the kernel. If it is not listed, run `uv sync --all-groups` from the project directory, then reload the window.

## Running the Project

### Dataset setup

Run all cells in [00_dataset_setup.ipynb](./00_dataset_setup.ipynb) to download, split, tokenize, and save the dataset. Processed data is stored at:

```text
data/processed/genz-to-english-tokenized/
```

This location is relative to the project root and is git-ignored, so generated dataset files are not committed. The initial download and tokenization can take time and require substantial disk space.

### Model File Download

This step is only required if you want to save time by downloading our benchmark-trained model files. If you want to fully rerun the project, including model training, you can skip this notebook.

Run the single cell in [0X_large_model_download.ipynb](./0X_large_model_download.ipynb) to download the model benchmarks. Trained models with their training and validation loss histories are stored at:

```text
/outputs/bart-*
```

```text
/outputs/learning_rate_histories
```

This location is relative to the project root, and the model files are git-ignored, so generated models are not committed. Model files are hosted in public Hugging Face repositories and must be downloaded, which can take time and use substantial disk space.

### Model Setup and Training

Run all cells in [01_fine_tuned_bart.ipynb](./01_fine_tuned_bart.ipynb) to train the fully fine-tuned, LoRA fine-tuned, and from-scratch trained models and plot their training and validation losses. If this notebook has already been run or the model and loss-history files have been downloaded, the data will instead be loaded and displayed.

The overall training results used in the following notebook are stored in:

```text
/outputs/training_results.json
```

### Model Evaluation

Run all cells in [02_model_evaluation.ipynb](./02_model_evaluation.ipynb) to test and evaluate the model selected as the best based on the `training_results.json` file.

## AI Usage Declaration

Generative artificial intelligence was used in the following ways to assist in the creation of this notebook:

- Debugging the connection between this GitHub repository and Google Colab to run our code on GPUs.
- Grammar checking for markdown text within the notebooks.
- General code debugging and error checking across all notebooks.
