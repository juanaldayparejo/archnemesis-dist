from enum import IntEnum

class NestedSamplingPriorDistributionEnum(IntEnum):
    """
    Defines values for prior distributions used in nested sampling
    """
    LOG_GAUSS = 0   # Log-gaussian distribution
    LOG_UNIFORM = 1 # Log-uniform distribution