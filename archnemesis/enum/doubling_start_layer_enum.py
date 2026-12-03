from enum import IntEnum

class DoublingStartLayerEnum(IntEnum):
    """
    Defines values for 'IDOUBLE'

    Used in 'Scatter_0.py', 'ForwardModel_0.py', 'Multiple_Scattering_Core.py' and 'Multiple_Scattering_Adjoint.py'

    Method used to calculate the thin initial layer of the adding-doubling multiple scattering calculation
    """
    FIRST_ORDER = 0 # Single-scattering initial layer at optical depth TAU*2**-NN, NN = INT(LOG2(TAU)) + 16, as in NEMESIS
    PADE = 1 # (2,2) Pade approximation of the exact solution of a thin layer
