# P-Value Mixture Model

A Python implementation of a four-component mixture model for p-values with publication bias correction.

## Overview

This project implements an Expectation-Maximization (EM) algorithm for fitting a four-component mixture model to p-values. The model accounts for both true null hypotheses and alternative hypotheses, as well as publication bias effects.

## Model Components

The mixture model consists of four components:

1. **U(0,1)** - True null hypotheses (unbiased)
2. **U(0,α)** - True null hypotheses with publication bias
3. **Beta(a,b)** - True alternative hypotheses (unbiased)
4. **TruncBeta(a,b; 0,α)** - True alternative hypotheses with publication bias

## Files

- `mixture_pvalue_em.py` - Main implementation of the PValueMixture class
- `demo.ipynb` - Jupyter notebook with usage examples and demonstrations
- `data.txt` - Sample p-value data for testing

## Usage

```python
import numpy as np
from mixture_pvalue_em import PValueMixture

# Load or generate p-values
p_values = np.loadtxt("data.txt")

# Fit the model
model = PValueMixture(
    alpha_init=0.05,
    a_init=0.4,
    b_init=1.8,
    n_starts=10,
    fix_alpha=True
).fit(p_values)

# Get results
model.print_summary()
posteriors = model.predict_proba()
labels = model.predict_labels()
```

## Features

- Robust initialization with multiple starting points
- Numerical stability improvements
- Regularization to prevent parameter drift
- Dirichlet prior to prevent component collapse
- Support for both fixed and estimated alpha values

## Requirements

- Python 3.7+
- NumPy
- SciPy

## License

This project is for research purposes.