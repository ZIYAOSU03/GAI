# AGENTS.md

## Cursor Cloud specific instructions

### Project overview

This repository contains a single Jupyter notebook (`Programming_Assignment_1.ipynb`) implementing the Transformer architecture ("Attention is All You Need") from scratch using PyTorch. It is an educational/academic project with no backend services, databases, or external dependencies.

### Dependencies

Python packages required (no `requirements.txt` in repo; implied by imports):
- `torch` (PyTorch, CPU build is sufficient)
- `numpy`, `pandas`, `seaborn`, `matplotlib`
- `jupyter`, `ipykernel`, `nbconvert` (for running/executing the notebook)

### Running the notebook

- **Interactive:** `jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --NotebookApp.token='' --NotebookApp.password=''` then open in browser.
- **Headless execution:** The notebook has 2 stream outputs missing the `name` field, which causes `nbconvert` validation errors. To execute headlessly, first fix these with a script that adds `"name": "stdout"` to stream outputs missing it, then run: `jupyter nbconvert --to notebook --execute <fixed_notebook> --ExecutePreprocessor.timeout=600`
- Full notebook execution takes ~2 minutes on CPU and includes training loops (5 epochs each for standard and SwiGLU Transformer).

### Linting / Testing

- No formal linter or test suite is configured. Validation is done by executing all notebook cells top-to-bottom and checking that all test assertions pass (e.g., `TransformerBlock test passed!`, `TransformerEncoder test passed!`, `TransformerDecoder passed the full forward pass test!`).
- Final training should produce test accuracies around 0.78-0.83 for the standard Transformer and 0.83-0.84 for the SwiGLU variant.
