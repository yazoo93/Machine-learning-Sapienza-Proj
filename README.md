## Reproduction command

From the project root, run:

```sh
python run_experiments.py
```

This command reproduces all 60 model fits, implementation checks, validation-based model selection, test evaluation, numerical results and plots.

## Required Python packages and versions

- Python 3.13.14
- NumPy 2.3.0
- Matplotlib 3.10.3
- scikit-learn 1.9.1

## Machine information

- Operating system: Microsoft Windows 11 Home 10.0.26300
- Architecture: x86_64
- Processor: AMD Ryzen 7 5700U with Radeon Graphics
- Physical cores: 8
- Logical CPUs: 16

## Run time

Total execution time: 2 min and 11 seconds, including data loading, implementation checksa and model training.

## Data files

The supplied datasets are included in the `data/` directory:

- `data/linear.npz`
- `data/xor.npz`
- `data/circles.npz`

Each dataset contains 6,000 training, 2,000 validation and 1,000 test examples. The supplied data manifest records array details and SHA-256 checksums.

## Random seeds

Network initialization uses NumPy `default_rng` with fixed seeds:

- 0
- 1
- 2

The same seeds are used for every network width and regularization penalty.

The supplied dataset generation seeds are:

- Linear: 1101
- XOR: 1102
- Circles: 1103

## Output locations

Numerical results are printed to the terminal and saved in the `results/` directory:

- `experiments.json`: implementation checks, validation results for all candidates, selected model metrics, width comparisons and training histories.
- `grid_linear.npz`, `grid_xor.npz`, `grid_circles.npz`: grid coordinates and model predictions used to generate the decision regions.
- `boundaries_linear.png`
- `boundaries_xor.png`
- `boundaries_circles.png`
- `curves_xor.png`
