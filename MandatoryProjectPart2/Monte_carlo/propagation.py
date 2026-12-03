from collections.abc import Callable
from typing import TypeVar

import numpy as np

Result = TypeVar("Result")


def propagate(
    rng: np.random.Generator,
    inputs: list[tuple],
    function: Callable[..., Result],
    n_samples: int,
) -> list[Result]:
    """Sample uncertain inputs and pass each set through a function.

    Each tuple in `inputs` describes one argument to `function`:
    - ("constant", value)
    - ("normal", mean, standard_deviation)
    - ("poisson", mean)
    - ("empirical", possible_values)
    - ("uniform", lower_bound, upper_bound)

    One value is sampled for each input and sample number. The function
    is called once for each complete set of sampled values.

    Args:
        rng: NumPy random number generator used to draw samples.
        inputs: Distribution specifications for the function's arguments.
        function: Function that combines one set of sampled input values.
        n_samples: Number of input sets to sample and propagate.

    Returns:
        A list containing the propagated result for each sample.

    Raises:
        ValueError: If an input specifies an unsupported distribution.
    """
    samples = []

    for input_spec in inputs:
        distribution = input_spec[0]

        if distribution == "constant":
            value = input_spec[1]
            samples.append(np.full(n_samples, value))

        elif distribution == "normal":
            mean = input_spec[1]
            sigma = input_spec[2]
            samples.append(
                rng.normal(loc=mean, scale=sigma, size=n_samples)
            )

        elif distribution == "poisson":
            lam = input_spec[1]
            samples.append(rng.poisson(lam=lam, size=n_samples))

        elif distribution == "empirical":
            values = input_spec[1]
            samples.append(rng.choice(values, size=n_samples))

        elif distribution == "uniform":
            low = input_spec[1]
            high = input_spec[2]
            samples.append(
                rng.uniform(low=low, high=high, size=n_samples)
            )

        else:
            raise ValueError(f"Unsupported distribution: {distribution!r}")

    results = []

    for i in range(n_samples):
        current_values = [sample[i] for sample in samples]
        result = function(*current_values)
        results.append(result)

    return results