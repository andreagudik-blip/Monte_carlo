from collections.abc import Callable
from typing import TypeVar
import numpy as np
from .kinds import RandomInput
Result = TypeVar("Result")



def propagate(
    rng: np.random.Generator,
    inputs: list[RandomInput],
    function: Callable[..., Result],
    n_samples: int,
) -> list[Result]:
    """Sample uncertain inputs and pass each set through a function.

    Each input is a RandomInput object representing a random
    variable or a constant. For each iteration, one value is
    drawn from each input using its sample method.

    Args:
    rng: NumPy random number generator used to draw samples.
    inputs: List of RandomInput objects representing the
        function's arguments.
    function: Function that combines the sampled input values.
    n_samples: Number of input sets to sample and propagate.

    Returns:
    A list containing the propagated result for each sample.
    """

    results = []
    
    for _ in range(n_samples):
        current_values=[variable.sample(rng) for variable in inputs]
        result = function(*current_values)
        results.append(result)

    return results