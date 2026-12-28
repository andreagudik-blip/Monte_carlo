import numpy as np
from typing import Any, Callable

class RandomInput:
    """Basic class for representing random variables."""
    
    def sample(self, rng: np.random.Generator) -> Any:
            """Draw one sample."""
            ...
               
class Constant(RandomInput):
    def __init__(self, value: Any) -> None:
        self.value = value

    def sample(self, rng: np.random.Generator) -> Any:
            """Return the constant value"""
            return self.value

class Empirical(RandomInput):
    """Empirical distribution based on observed values."""
    def __init__(self,values:Any)-> None:
         """Initialize the empirical distribution with observed values."""
         self.values=values

    def sample(self, rng: np.random.Generator) -> Any:
         """Draw one random observation from the stored values with replacement."""
         return rng.choice(self.values)


         
class Model(RandomInput):
     """Represent a user-defined sampling model."""


     def __init__(self,model:Callable[[np.random.Generator],Any])->None:
        """Initialize the model with a user-defined function."""
        self.model = model

     def sample(self,rng:np.random.Generator)->Any:
        """Draw one sample using the stored model."""
        return self.model(rng)
