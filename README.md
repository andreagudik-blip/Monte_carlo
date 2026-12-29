# Monte Carlo Uncertainty Propagation Package

This package is designed to perform Monte Carlo uncertainty
propagation. 
It allows users to represent uncertain input variables using different 
probability distributions and investigate how these uncertainties propagate 
through a function.


## How to install

Clone the repository:

```bash
git clone https://github.com/andreagudik-blip/Monte_carlo.git
cd Monte_carlo
```


Activate the environment and install the package:


```bash
conda activate datf
pip install -e .
```

## Main API

### RandomInput

Base class for representing random variables.
All subclasses implement a sample(rng) method.

### Input types

- Constant(value): Returns a constant fixed.
- Normal(mean, std): Samples from a normal distribution.
- Uniform(low, high): Samples from a uniform distribution.
- Poisson(lam): Samples from a Poisson distribution.
- Empirical(values): Samples from observed values with replacement.
- Model(model): Samples using a user-defined function.

### Propagation

propagate(rng, inputs, function, n_samples)

Draws one value from each input, evaluates the given function,
and repeats the process n_samples times.

## Example

```python
import numpy as np
from Monte_carlo import Normal, Constant, propagate

rng = np.random.default_rng(42)

def area(length: float, width: float) -> float:
    """Calculate the area of a rectangle."""
    return length * width

inputs = [Normal(10, 2), Constant(5)]

results = propagate(rng, inputs, area, 10000)

print("Mean:", np.mean(results))
print("Standard deviation:", np.std(results))
```

The expected mean is approximately 50, and the expected
standard deviation is approximately 10.