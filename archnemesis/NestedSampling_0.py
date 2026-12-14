#!/usr/local/bin/python3
# -*- coding: utf-8 -*-
#
# archNEMESIS - Python implementation of the NEMESIS radiative transfer and retrieval code
# NestedSampling_0.py - Object to run nested sampling retrievals.
#
# Copyright (C) 2025 Juan Alday, Joseph Penn, Patrick Irwin,
# Jack Dobinson, Jon Mason, Jingxuan Yang
#
# This file is part of archNEMESIS.
#
# archNEMESIS is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

#from archnemesis import *
import os
import sys
from typing import Self

import scipy
import numpy as np
import corner
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import archnemesis as ans
import archnemesis.Files
from archnemesis.ForwardModel_0 import ForwardModel_0
from archnemesis.helpers.text_fmt_helper import format_measurement

from archnemesis.enum import NestedSamplingPriorDistributionEnum

from ._DumpStrMixin import DumpStrMixin

import archnemesis.cfg.logs as logging
_lgr = logging.getLogger(__name__)
_lgr.setLevel(logging.DEBUG)

pymultinest = NotImplemented
solve = NotImplemented


class NestedSampling_0(DumpStrMixin):
    
    def __init__(self, N_LIVE_POINTS=400, nemesisC=False):
        
        """
            Inputs
            ------
            @param N_LIVE_POINTS: int,
                Number of live points in retrieval 
            @param nemesisC: bool,
                Use the NEMESIS C forward model when True.

            Methods
            -------
            NestedSampling.reduced_chi_squared()
            NestedSampling.LogLikelihood()
            NestedSampling.Prior()
            NestedSampling.make_plots()
        """
        
        try:
            import pymultinest as _pymultinest # noqa F401
        except ImportError:
            _lgr.critical('PyMultiNest is not installed. Please download this before attempting to run retrievals with nested sampling. Instructions on installation can be found here: http://johannesbuchner.github.io/PyMultiNest/install.html')
            raise
        else:
            from pymultinest.solve import solve as _solve # noqa F401
            global pymultinest
            global solve
            pymultinest = _pymultinest
            solve = _solve
        
        self.N_LIVE_POINTS = N_LIVE_POINTS
        self.nemesisC = nemesisC
        
        # Deferred attributes
        self.ForwardModel = None                  # Forward model to use
        self.XA = None                            # State vector to start with
        self.XA_ERR = None                        # Error on state vector to start with
        self.Y = None                             # Measurement
        self.Y_ERR = None                         # Error on measurement
        self.sv_variable_param_idxs = None        # Indices of the elements of the state vector that can vary (i.e. that are not fixed)
        self.priors = None                        # Prior distribution of the varying elements of the state vector
        self.prefix = None                        # Folder that contains the nested sampling results
        self.sv_variable_param_names = None       # Parameter names of the elements of the state vector that can vary (NOTE: these are just strings of the indices for now)
        self.result = None                        # Dictionary containing the result. Has keys ("logZ", "logZerr", "samples")

    @classmethod
    def create_from(
            cls, 
            Variables     : ans.Variables_0,
            Measurement   : ans.Measurement_0,
            ForwardModel  : ans.ForwardModel_0,
            n_live_points : int                = 400,
            NS_prefix     : str                = 'chains/', 
            nemesisSO     : bool               = False, 
            nemesisL      : bool               = False, 
            nemesisdisc   : bool               = False, 
            nemesisPT     : bool               = False, 
            nemesisC      : bool               = False,
    ) -> Self:
        assert nemesisSO == False, "Nested sampling cannot run with solar occultation optimisations"
        assert nemesisL == False, "Nested sampling cannot run with multiple limb geometery optimisations"
        assert nemesisdisc == False, "Nested sampling cannot run with disc averaged observation optimisations"
        assert nemesisPT == False, "Nested sampling cannot run with primary transit observation optimisations"
        
        instance = NestedSampling_0(N_LIVE_POINTS=n_live_points, nemesisC=nemesisC)
        
        # Defining the NestedSampling class
        instance.load_apriori_state_vector_data(Variables)
        instance.load_measurement_data(Measurement)
        instance.set_priors(NestedSamplingPriorDistributionEnum.LOG_GAUSS)

        # Making the retrieval folder
        instance.set_retrieval_folder(NS_prefix)
        
        instance.ForwardModel = ForwardModel
        
        return instance

    @property
    def n_params(self) -> int:
        return len(self.sv_variable_param_idxs)

    def load_apriori_state_vector_data(self, Variables : ans.Variables_0):
        self.XA = Variables.XA
        self.XA_ERR = np.sqrt(Variables.SA.diagonal())
        
        self.sv_variable_param_idxs = []
        self.sv_variable_param_names = []
        
        for mp_element in Variables.iter_model_parameter_elements():
            if not mp_element.is_fixed:
                self.sv_variable_param_idxs.append(mp_element.sv_idx)
                self.sv_variable_param_names.append(mp_element.name)
        
    
    def load_measurement_data(self, Measurement : ans.Measurement_0):
        self.Y = Measurement.Y
        self.Y_ERR = np.sqrt(Measurement.SE.diagonal())
    
    def set_priors(self, nested_sampling_prior_distribution_enum : NestedSamplingPriorDistributionEnum):
        """
            Setting up prior distributions - right now, this just sets up log-gaussians with a standard deviation
            equal to what is specified in the .apr file. Setting `nested_sampling_prior_distribution_enum` = 1
            uses log uniform distribution.
        """
        assert self.XA is not None, "NestedSampling_0 instance must have apriori state vector values before setting priors" 
        assert self.XA_ERR is not None, "NestedSampling_0 instance must have apriori state vector errors before setting priors" 
        assert self.sv_variable_param_idxs is not None, "NestedSampling_0 instance must have selected the instances of the state vector that vary before setting priors" 
        
        self.priors = [] # populate in loop

        
        for i in self.sv_variable_param_idxs:
            if nested_sampling_prior_distribution_enum == NestedSamplingPriorDistributionEnum.LOG_GAUSS:
                self.priors.append(scipy.stats.norm(self.XA[i], self.XA_ERR[i]).ppf)
                
            elif nested_sampling_prior_distribution_enum == NestedSamplingPriorDistributionEnum.LOG_UNIFORM:
                self.priors.append(lambda x, i=i: x * (self.XA[i] + self.XA_ERR[i] - \
                                                       self.XA[i] + 5*self.XA_ERR[i]) + \
                                                       self.XA[i] - 5*self.XA_ERR[i]
                )
            
            else:
                raise RuntimeError(f'NestedSampling_0::set_priors(...) got unknown value for {nested_sampling_prior_distribution_enum=}')

    def set_retrieval_folder(self, dir : str):
        self.prefix = dir
        if os.path.exists(self.prefix):
            assert os.path.isdir(self.prefix), f"NestedSampling_0::set_retrieval_folder(...) If specified path '{self.prefix}' exists it must be a directory"
        else:
            os.makedirs(self.prefix)

    def chi_squared(self, a,b,err):
        """
        Calculate chi^2/n statistic.
        """        
        return np.sum(((a - b.T.flatten())**2)/(err**2))

    def LogLikelihood(self, param_values : np.ndarray) -> float:
        """
        Compute likelihood - run a forward model and compare to spectrum.
        
        ## Arguments ##
            param_values : np.ndarray[self.n_params]
                The values of the parameters to compute the log likelihood for (transformed from unit cube by `self.Prior(...)`) 
        
        ## Returns ##
            log_likelihood : float
                The "goodness value" of our model. I.e. how much we expect the answer given our prior distribution and parameter values.
        """   
        
        self.ForwardModel.Variables.XN[self.sv_variable_param_idxs] = param_values 
        
        original_stdout = sys.stdout  
        try:
            sys.stdout = open(os.devnull, 'w')  # Redirect stdout
            if self.nemesisC:
                YN = self.ForwardModel.nemesisCfm()
            else:
                YN = self.ForwardModel.nemesisfm()
        finally:
            sys.stdout.close()  # Close the devnull
            sys.stdout = original_stdout  # Restore the original stdout
        
        return -self.chi_squared(self.Y,YN,self.Y_ERR)/2
    
    def Prior(self, cube : np.ndarray) -> np.ndarray: # [self.n_params] values transformed FROM the unit cube
        """
        Map unit `cube` to prior distributions.
        """  
        
        cube1 = cube.copy()
        for i in range(self.n_params):
              cube1[i] = self.priors[i](cube1[i])

        return cube1
    
    def make_plots(self):
        """
        Cornerplot of results with analytical prior.
        """

        prior_means = self.XA
        prior_stds = self.XA_ERR

        # Initialize the analyzer
        a = pymultinest.Analyzer(n_params=self.n_params, outputfiles_basename=self.prefix)
        #s = a.get_stats()

        _lgr.info('Creating marginal plot ...')

        # Extract data and weights
        data_array = a.get_data()
        weights = data_array[:, 0]
        data = data_array[:, 2:]

        # Apply weight mask (optional, depending on your data)
        mask = weights > 1e-4
        data_masked = data[mask, :]
        weights_masked = weights[mask]

        # Determine axis ranges from posterior samples
        ranges = []
        for i in range(len(self.sv_variable_param_names)):
            min_val = np.nanmin(data_masked[:, i])
            max_val = np.nanmax(data_masked[:, i])
            ranges.append((min_val-0.01, max_val+0.01))

        # Plot posterior samples
        figure = corner.corner(
            data_masked,
            weights=weights_masked,
            labels=self.sv_variable_param_names,
            show_titles=True,
            color='blue',
            range=ranges,
            bins=50,  # Adjust as needed
            hist_kwargs={'density': True},
            plot_contours=True,
            fill_contours=False,
            contour_colors=['blue'],
            smooth=1.0,
            data_kwargs={'alpha': 0.5},  # Adjust transparency
        )

        # Overlay analytical prior
        axes = np.array(figure.axes).reshape((len(self.sv_variable_param_names), len(self.sv_variable_param_names)))

        for i in range(len(self.sv_variable_param_names)):
            x = np.linspace(ranges[i][0], ranges[i][1], 1000)
            y = (
                (1 / (np.sqrt(2 * np.pi) * prior_stds[self.sv_variable_param_idxs[i]]))
                * np.exp(-0.5 * ((x - prior_means[self.sv_variable_param_idxs[i]]) / prior_stds[self.sv_variable_param_idxs[i]])**2)
            )
            y *= np.max(np.histogram(data_masked[:, i], bins=50, density=True)[0])
            ax = axes[i, i]
            ax.plot(x, y, color='red', lw=2, label='Prior')

        # Add legends
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color='blue', lw=2, label='Posterior'),
            Line2D([0], [0], color='red', lw=2, label='Prior')
        ]
        figure.legend(handles=legend_elements, loc='upper right')

        plt.savefig(self.prefix + 'corner.png')
        plt.close()

    def push_result_to_posterior_state_vector(
            self, 
            posterior_state_vector : np.ndarray, # [nx]
            posterior_covariance_matrix : np.ndarray, # [nx,nx]
    ):
        """
            Set elements of `posterior_state_vector` and `posterior_covariance_matrix` to the mean and variances of the resultant samples.
            
            Can be used to set values on `Variables_0` instance via 
            `NestedSampling.pus_result_to_posterior_state_vector(Variables.NX, Variables.SX)`
            
            
            ## ARGUMENTS ##
            
            posterior_state_vector : np.ndarray # [nx]
                State vector to set elements of.
            
            posterior_covariance_matrix : np.ndarray # [nx,nx]
                Covariance matrix to set elements of.
            
            
            ## RETURNS ##
            
                None
        """
        if not hasattr(self, 'result') or ((ns_sample_dict := self.result.get('samples',None)) is None):
            raise AttributeError("No results found. Cannot push posterior state vector before the sampling process has been completed.")
        
        # NOTE: The nested sampling algorithm just uses the RAW values of paramters that are in the state vector
        #       therefore we don't have to worry about reversing any applied logs here.
        for param_name, param_sv_idx in zip(self.sv_variable_param_names, self.sv_variable_param_idxs):
            posterior_value = ns_sample_dict[:, param_sv_idx].mean()
            posterior_variance = ns_sample_dict[:, param_sv_idx].var()
            posterior_state_vector[param_sv_idx] = posterior_value
            posterior_covariance_matrix[param_sv_idx, param_sv_idx] = posterior_variance
        return

    def extract(self):
        """
        Extracts the fitted parameter values and their uncertainties.

        Returns:
        --------
        dict
            A dictionary with parameter names as keys and tuples of 
            (mean, standard deviation) as values.
        """
        
        if not hasattr(self, 'result') or ((ns_sample_dict := self.result.get('samples',None)) is None):
            raise AttributeError("No results found. Cannot push posterior state vector before the sampling process has been completed.")
        
        # NOTE: The nested sampling algorithm just uses the RAW values of paramters that are in the state vector
        #       therefore we don't have to worry about reversing any applied logs here.
        posterior_param_dict = {
            param_name : (ns_sample_dict[:, param_sv_idx].mean(), ns_sample_dict[:, param_sv_idx].std()) 
                for param_name, param_sv_idx in zip(self.sv_variable_param_names, self.sv_variable_param_idxs)
        }
        return posterior_param_dict
        
    def compare(self):
        """
        Plots a corner plot of the current run's posterior samples and compares them
        to Gaussian distributions derived from retprof and reterr from a .mre file.

        Parameters
        ----------
        """
        lat, lon, ngeom, ny, wave, specret, specmeas, specerrmeas, nx, Var, aprprof, aprerr, retprof, reterr = ans.Files.read_mre(self.ForwardModel.runname)

        # Load posterior samples from the current run
        analyzer = pymultinest.Analyzer(n_params=len(self.sv_variable_param_names), outputfiles_basename=self.prefix)
        data_array = analyzer.get_data()
        weights = data_array[:, 0]
        samples = data_array[:, 2:]

        # Mask low-weight samples (optional)
        mask = np.ones(weights.shape, dtype=bool)
        #mask = weights > 1e-4
        samples_masked = samples[mask, :]
        weights_masked = weights[mask]

        # Load the covariance matrix for optimal estimation
        full_covariance_matrix = ans.Files.read_cov(self.ForwardModel.runname)[9]

        # Extract the relevant submatrix corresponding to the parameters
        covariance_matrix = full_covariance_matrix[np.ix_(self.sv_variable_param_idxs, self.sv_variable_param_idxs)]

        # Compute the mean vector in log-space
        mean_vector = np.log(retprof[self.sv_variable_param_idxs, 0])

        try:
            # Attempt Cholesky decomposition to check positive definiteness
            np.linalg.cholesky(covariance_matrix)
        except np.linalg.LinAlgError:
            # If not positive definite, add a small value to the diagonal
            epsilon = 1e-10
            covariance_matrix += epsilon * np.eye(self.n_params)
            _lgr.info("Covariance matrix was not positive definite. Added small epsilon to diagonal.")

        # Generate Gaussian samples using the covariance matrix
        num_gaussian_samples = 100000
        gaussian_samples = np.random.multivariate_normal(mean=mean_vector, cov=covariance_matrix, size=num_gaussian_samples)

        # Create a corner plot for the nested sampling posterior
        figure = corner.corner(
            samples_masked,
            weights=weights_masked,
            labels=self.sv_variable_param_names,
            color="blue",
            bins=50,
            hist_kwargs={'density': True},
            show_titles=True,
            plot_contours=True,
            fill_contours=False,
            contour_colors=["blue"],
            title_fmt=".2f",
            smooth=1.0
        )

        # Overlay the Gaussian distributions from optimal estimation
        corner.corner(
            gaussian_samples,
            labels=self.sv_variable_param_names,
            color="red",
            bins=50,
            hist_kwargs={'density': True},
            show_titles=False,
            plot_contours=True,
            fill_contours=False,
            plot_datapoints=False,  # Hide individual points for clarity
            contour_colors=["red"],
            fig=figure,
            smooth=1.0
        )

        # Add a legend to differentiate between the two posteriors
        legend_elements = [
            Line2D([0], [0], color="blue", lw=2, label="Nested Sampling Posterior"),
            Line2D([0], [0], color="red", lw=2, label="Optimal Estimation Result"),
        ]
        figure.legend(handles=legend_elements, loc="upper right")

        plt.show()

    def run(self) -> Self:
        return coreretNS_impl(self)



def coreretNS(
        runname,
        Variables,
        Measurement,
        Atmosphere,
        Spectroscopy,
        Scatter,
        Stellar,
        Surface,
        CIA,
        Layer,
        Telluric,
        NS_prefix='chains/', 
        nemesisSO=False, 
        nemesisL=False, 
        nemesisdisc=False, 
        nemesisPT=False, 
        nemesisC=False
) -> NestedSampling_0:
    """
        FUNCTION NAME : coreretNS()
        
        DESCRIPTION : 

            This subroutine runs Nested Sampling to fit an atmospheric model to a spectrum, and gives
            a good idea of the distribution of fitted parameters.

        INPUTS :
       
            runname :: Name of the Nemesis run
            Variables :: Python class defining the parameterisations and state vector
            Measurement :: Python class defining the measurements 
            Atmosphere :: Python class defining the reference atmosphere
            Spectroscopy :: Python class defining the spectroscopic parameters of gaseous species
            Scatter :: Python class defining the parameters required for scattering calculations
            Stellar :: Python class defining the stellar spectrum
            Surface :: Python class defining the surface
            CIA :: Python class defining the Collision-Induced-Absorption cross-sections
            Layer :: Python class defining the layering scheme to be applied in the calculations
            Telluric :: Python class defining the parameters to calculate the Telluric absorption

        OUTPUTS :

            NestedSampling :: Python class containing information from the retrieval (in `NestedSampling.result`).
 
        CALLING SEQUENCE:
        
            NestedSampling = coreretNS(runname,Variables,Measurement,Atmosphere,Spectroscopy,Scatter,Stellar,Surface,CIA,Layer,Telluric)
 
        MODIFICATION HISTORY : Joe Penn (09/10/24)

    """
    NestedSampling = NestedSampling_0.create_from(
        Variables,
        Measurement,
        ForwardModel_0(
            runname=runname, 
            Atmosphere=Atmosphere,
            Surface=Surface,
            Measurement=Measurement,
            Spectroscopy=Spectroscopy,
            Telluric=Telluric,
            Stellar=Stellar,
            Scatter=Scatter,
            CIA=CIA,
            Layer=Layer,
            Variables=Variables
        ),
        NS_prefix=NS_prefix, 
        nemesisSO=nemesisSO, 
        nemesisL=nemesisL, 
        nemesisdisc=nemesisdisc, 
        nemesisPT=nemesisPT, 
        nemesisC=nemesisC,
    )
    
    return coreretNS_impl(NestedSampling)




def coreretNS_impl(NestedSampling : NestedSampling_0) -> NestedSampling_0:
    """
        FUNCTION NAME : coreretNS()
        
        DESCRIPTION : 

            This subroutine runs Nested Sampling to fit an atmospheric model to a spectrum, and gives
            a good idea of the distribution of fitted parameters.

        INPUTS :
       
            NestedSampling :: Python class defining the problem to run.

        OUTPUTS :

            NestedSampling :: The same object as input, but containing information from the retrieval in `NestedSampling.result`
 
        CALLING SEQUENCE:
        
            NestedSampling = coreretNS(NestedSampling)
 
    """
    from mpi4py import MPI

    # This function should be launched in parallel. We set up the MPI environment.
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    #size = comm.Get_size()

    comm.barrier() # Wait for all MPI threads to get here before continuing.
    
    # run MultiNest
    NestedSampling.result = solve(
        LogLikelihood        = NestedSampling.LogLikelihood, 
        Prior                = NestedSampling.Prior, 
        n_dims               = NestedSampling.n_params, 
        outputfiles_basename = NestedSampling.prefix, 
        verbose              = True, 
        n_live_points        = NestedSampling.N_LIVE_POINTS,
        evidence_tolerance   = 0.5,
    )

    #Print parameters
    if rank == 0:
        logZ = NestedSampling.result['logZ']
        logZerr = NestedSampling.result['logZerr']
        samples = NestedSampling.result['samples']
        _lgr.info('')
        _lgr.info(f'Evidence: {logZ:1f} +- {logZerr:1f}')
        _lgr.info('')
        _lgr.info('Parameter values:')
        for name, col in zip(NestedSampling.sv_variable_param_names, samples.transpose()):
            _lgr.info(f'    {name: <32} : {format_measurement(col.mean(), col.std())}')
            #_lgr.info(f'    {name: <32} : {col.mean():+3f} +- {col.std():.3f}')
    
    comm.barrier() # Wait for all MPI threads to get here before continuing.
    
    return NestedSampling
