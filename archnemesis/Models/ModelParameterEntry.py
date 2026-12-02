
from typing import TYPE_CHECKING, NamedTuple
import dataclasses as dc


import numpy as np

if TYPE_CHECKING:
    m = "Number of elements of the parameter"

class ModelParameterElement(NamedTuple):
    """
        Holds the same data as `ModelParameterEntry`, but for each element of the parameter
    """
    name : str                # Canonical name of the parameter element (usually "<model_id>::<parameter_name>[<parameter_element_index>]"
    p_idx : int               # Index of the element of the parameter
    sv_idx : int              # Index of the element of the parameter in the state vector
    is_fixed : bool           # If this element is fixed or not in the state vector
    is_log : bool             # If this element is stored as a log or not in the state vector
    is_num_grad : bool        # If this element is involved in the numerical gradient calculations of the state vector
    apriori_value : float     # The apriori value of the element (unlogged)
    apriori_error : float     # The apriori error of the element (unlogged)
    posterior_value : float   # The posterior value of the element (unlogged)
    posterior_error : float   # The posterior error of the element (unlogged)

@dc.dataclass
class ModelParameterEntry:
    """
    A holder class that holds the value(s) of a model parameter.
    
    # ATTRIBUTES #
        
        model_id : int
            The id of the model that the state vector entry is associated with
        
        name : str
            Name of the parameter
        
        sv_slice : slice
            Slice of the state vector that the parameter is associated with. sv_slice.end - sv_slice.start = 'm'
            where 'm' is the number of entries in the state vector associated with the parameter.
        
        sv_idxs  : np.ndarray[['m'],int]  
            Indices of this parameter in the state vector.
        
        is_fixed : np.ndarray[['m'],bool]
            Array of boolean flags for each element of the parameter, if True the element is fixed (i.e. it is
            not retrieved and should be identical between the apriori/posterior values)
        
        is_log : np.ndarray[['m'],bool]
            Array of boolean flags for each element of the parameter, if True the element is logged when stored
            in the state vector (but the values stored on this object have already be un-logged.
        
        is_num_grad : np.ndarray[['m'],bool]
            Array of boolean flags for each element of the parameter, if True the element is included in
            numerical gradient calculations.
        
        apriori_value : np.ndarray[['m'],float]
            Value of each element of the parameter in the apriori state vector. The value has been 'unlogged'
            where applicable.
        
        apriori_error : np.ndarray[['m'],float]
            Error of each element of the parameter in the apriori state vector. The error has been 'unlogged'
            where applicable.
        
        posterior_value : np.ndarray[['m'],float]
            Value of each element of the parameter in the posterior state vector. The value has been 'unlogged'
            where applicable.
        
        posterior_error : np.ndarray[['m'],float]
            Error of each element of the parameter in the posterior state vector. The error has been 'unlogged'
            where applicable.
    """
    model_id : int # ID number of the model this is a parameter for
    name : str # Name of the parameter
    sv_slice : slice # slice object that can select values for this parameter from the state vector (and things that share layout with the state vector)
    sv_idxs  : np.ndarray[['m'],int]  # Indices of this parameter in the state vector
    is_fixed : np.ndarray[['m'],bool] # flag to indicate if the parameter is fixed or can the apriori_value and posterior_value be different?
    is_log   : np.ndarray[['m'],bool] # flag to indicate if the parameter is stored as a logged value or not.
    is_num_grad : np.ndarray[['m'],bool] # flag to indicate if the parameter is included in numerical gradient calculations or not.
    apriori_value : np.ndarray[['m'],float] # value before retrievel
    apriori_error : np.ndarray[['m'],float] # error before retrievel
    posterior_value : np.ndarray[['m'],float] # value after retrieval
    posterior_error : np.ndarray[['m'],float] # error after retrieval
    
    def iter_elements(self) -> tuple[ModelParameterElement]:
        for p_idx, (sv_idx, is_fix, is_log, is_num_grad, apriori_value, apriori_err, post_value, post_err) in enumerate(zip(self.sv_idxs, self.is_fixed, self.is_log, self.is_num_grad, self.apriori_value, self.apriori_error, self.posterior_value, self.posterior_error)):
            yield ModelParameterElement(
                f'[{sv_idx}]{self.model_id}::{self.name}[{p_idx}]',
                p_idx,
                sv_idx,
                is_fix,
                is_log,
                is_num_grad,
                apriori_value,
                apriori_err,
                post_value,
                post_err
            )