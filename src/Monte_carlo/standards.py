import numpy as np
from .kinds import RandomInput

class Normal(RandomInput):
    def __init__(self,mean:float,std:float) -> None:
        """Initialize the normal distribution with its parameters""" 
        self.mean = mean 
        self.std = std




    def sample(self, rng: np.random.Generator) -> float:
        """Draw one sample from the normal distribution."""
        return rng.normal(self.mean, self.std)



class Uniform(RandomInput):
    def __init__(self,low:float,high:float) -> None:
        """Initialize the uniform distribution with its parameters""" 
        self.low=low 
        self.high=high

    def sample(self, rng:np.random.Generator) -> float:
        """Draw one sample from the uniform distribution."""
        return rng.uniform(self.low, self.high)

class Poisson(RandomInput) :
    def __init__(self,lam:float) -> None:
        """Initialize the Poisson distribution with its parameters""" 
        self.lam=lam
        
    def sample(self, rng:np.random.Generator) -> int:
        """Draw one sample from the poisson distribution."""
        return rng.poisson(self.lam)