from collections.abc import Callable
import numpy as np


def propagate(
    rng: np.random.Generator,
    inputs: list[tuple],
    function: Callable,
    n_samples: int,
    
)-> list:
    """Propagate uncertain inputs through a function.

    Args:
        rng: NumPy random number generator.
        inputs: Distribution names and their parameters.
        function: Function that combines the sampled inputs.
        n_samples: Number of samples to draw.
    """

    samples = []
    for input_spec in inputs:
        distribution = input_spec[0] # Identify the distribution described by input_spec
       
        if distribution=="constant":
            samples.append(np.full(n_samples, input_spec[1])) # Create an array containing the constant value repeated n_samples times


        elif distribution=="normal":
            mean=input_spec[1]
            sigma=input_spec[2]
            samples.append(rng.normal(loc=mean,scale=sigma,size=n_samples))

        elif distribution=="poisson":
            lam=input_spec[1]
            samples.append(rng.poisson(lam=lam,size=n_samples))

        elif distribution=="empirical":
            values=input_spec[1]
            samples.append(rng.choice(values, size=n_samples))
        elif distribution=="uniform":
              low = input_spec[1]
              high = input_spec[2]
              samples.append(rng.uniform(low=low, high=high, size=n_samples))
            
        pass

    results=[]

    for i in range(n_samples):
        current_values = [sample[i] for sample in samples]
        result = function(*current_values)
        results.append(result)
# Apply the function to each set of sampled inputs
    return results

