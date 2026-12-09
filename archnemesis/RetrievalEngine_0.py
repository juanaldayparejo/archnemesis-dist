"""
NOTE: Currently unused

This is intended to be a parent class for all classes that perform retrievals. This way we can have a consistent interface
when dealing with OptimalEstimation, NestedSampling, or whatever else we want to use.
"""

import dataclasses as dc

import numpy as np


@dc.dataclass(slots=True)
class RetrievalState:
	apriori_state_vector            : np.ndarray # [NX]
	apriori_covariance_matrix       : np.ndarray # [NX,NX]
	posterior_state_vector          : np.ndarray # [NX]
	posterior_covariance_matrix     : np.ndarray # [NX,NX]
	observed_data                   : np.ndarray # [NY]
	observed_data_covariance_matrix : np.ndarray # [NY,NY]
	modelled_data                   : np.ndarray # [NY]
	modelled_data_covariance_matrix : np.ndarray # [NY,NY]
	jacobian                        : np.ndarray # [NX,NY]


@dc.dataclass(slots=True)
class ForwardModelBase:
	def __call__(
			self,
			state_vector : np.ndarray,
	) -> np.ndarray: # [NY] modelled_data
		raise NotImplementedError('This method must be implemented by a subclass')


@dc.dataclass(slots=True)
class RetrievalEngine_0:
	
	state         : RetrievalState
	forward_model : ForwardModelBase
	
	def write_hdf5(self, runname):
		raise NotImplementedError('This method must be implemented by subclasses')
	
	def read_hdf5(self, runname):
		raise NotImplementedError('This method must be implemented by subclasses')
	
	def write_input_hdf5(self, runname):
		raise NotImplementedError('This method must be implemented by subclasses')
	
	def write_output_hdf5(self, runname):
		raise NotImplementedError('This method must be implemented by subclasses')
	
	def read_input_hdf5(self, runname):
		raise NotImplementedError('This method must be implemented by subclasses')
	
	def read_output_hdf5(self, runname):
		raise NotImplementedError('This method must be implemented by subclasses')
	
	def write_legacy(self, runname):
		raise NotImplementedError('This method must be implemented by subclasses')
	
	def read_legacy(self, runname):
		raise NotImplementedError('This method must be implemented by subclasses')
	
	def write_input_legacy(self, runname):
		raise NotImplementedError('This method must be implemented by subclasses')
	
	def write_output_legacy(self, runname):
		raise NotImplementedError('This method must be implemented by subclasses')
	
	def read_input_legacy(self, runname):
		raise NotImplementedError('This method must be implemented by subclasses')
	
	def read_output_legacy(self, runname):
		raise NotImplementedError('This method must be implemented by subclasses')