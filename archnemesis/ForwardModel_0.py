#!/usr/local/bin/python3
# -*- coding: utf-8 -*-
#
# archNEMESIS - Python implementation of the NEMESIS radiative transfer and retrieval code
# ForwardModel_0.py - Object to represent the forward model calculations.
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
#from archnemesis.Models import Models

#import traceback

from typing import Any, Callable
from functools import partial
import os
from copy import deepcopy
import copy

import numpy as np
import scipy as sp
import scipy.interpolate

import matplotlib.pyplot as plt

from numba import jit
from joblib import Parallel, delayed


import archnemesis as ans
from archnemesis.AtmCalc_0 import AtmCalc_0
from archnemesis.Path_0 import Path_0

import archnemesis.enum
from archnemesis.enum import (
    AtmosphericProfileFormatEnum,
    PathCalcEnum,
    SpectralCalculationModeEnum,
    ScatteringCalculationModeEnum,
    SpectraUnitEnum,
    LowerBoundaryConditionEnum,
    WaveUnitEnum,
    PathObserverPointingEnum,
    RayleighScatteringModeEnum,
    ZenithAngleOriginEnum,
    AerosolPhaseFunctionCalculationModeEnum,
    LayerTypeEnum,
)

from archnemesis.Data.constants import (
    igl_rho_n_STP_um, # ideal gas law number density (molecules per cubic micron)
    atm_to_pascal,
    um_to_cm,
    cm_to_um,
    cm3_to_um3,
    cm_to_m,
    cm2_to_m2,
    um2_to_cm2,
)

from ._DumpStrMixin import DumpStrMixin

import archnemesis.cfg.logs as logging
_lgr = logging.getLogger(__name__)
_lgr.setLevel(logging.INFO)

#!/usr/local/bin/python3
# -*- coding: utf-8 -*-

###############################################################################################

"""
Created on Tue Mar 15 2022

@author: juanalday

Forward Model Class.
"""

_DONE_GAS_SPECTROSCOPY_DATA_WARNING_ONCE_FLAG = False

class ForwardModel_0(DumpStrMixin):

    _warned = set()   #Keys of the warnings already issued (warn_once)

    @classmethod
    def warn_once(cls, key, message):
        """
        Log a warning only the first time it is issued in this process (for warnings that would otherwise be repeated
        in every forward model)
        """
        if key not in cls._warned:
            cls._warned.add(key)
            _lgr.warning(message)
    
    @classmethod
    def get_DONE_GAS_SPECTROSCOPY_DATA_WARNING_ONCE_FLAG(cls):
        return _DONE_GAS_SPECTROSCOPY_DATA_WARNING_ONCE_FLAG
    
    @classmethod
    def set_DONE_GAS_SPECTROSCOPY_DATA_WARNING_ONCE_FLAG(cls):
        global _DONE_GAS_SPECTROSCOPY_DATA_WARNING_ONCE_FLAG
        _DONE_GAS_SPECTROSCOPY_DATA_WARNING_ONCE_FLAG = True
    
    @classmethod
    def reset_DONE_GAS_SPECTROSCOPY_DATA_WARNING_ONCE_FLAG(cls):
        global _DONE_GAS_SPECTROSCOPY_DATA_WARNING_ONCE_FLAG
        _DONE_GAS_SPECTROSCOPY_DATA_WARNING_ONCE_FLAG = True

    def __init__(self, 
            runname='wasp121', 
            Atmosphere=None, 
            Surface=None,
            Measurement=None, 
            Spectroscopy=None, 
            Stellar=None, 
            Scatter=None,
            CIA=None, 
            Layer=None, 
            Variables=None, 
            Telluric=None, 
            Emissions=None,
            adjust_hydrostat=True,
            NCores=None
    ):

        """
            Forward Model class

            The Forward Model class compiles different function required to perform the radiative transfer calculations.
            It takes as arguments the different Reference Classes, which provide all the required information to compute
            the forward model. The Forward Model class then modifies and uses this information to perform the calculations.


            Inputs (Reference classes)
            ------
            @class Atmosphere:,
                Class defining the Atmosphere
            @class Surface:,
                Class defining the Surface
            @class Measurement:,
                Class defining the Measurement
            @class Scatter:,
                Class defining the Scatter
            @class Spectroscopy:,
                Class defining the Spectroscopy
            @class Stellar:,
                Class defining the Stellar
            @class CIA:,
                Class defining the CIA
            @class Layer:,
                Class defining the Layer
            @class Variables:,
                Class defining the Variables
            @class Telluric:,
                Class defining the Telluric
            @class Emissions:,
                Class defining the Emissions
            @log adjust_hydrostat:,
                Flag indicating whether the re-adjustment of the pressure or altitude levels
                based on the hydrostatic equilibrium equation must be performed or not.

            Attributes (Attribute classes)
            ----------

            Note: The classes appear to be duplicated, some of them having an X in the end.
            The main difference between these two types is that ones are the reference classes
            given as an input, and which are not varied through the Forward Model. The other ones
            are the reference classes modified by the model paramterisations and varied through
            the calculations to calculate a specific forward model

            @attribute AtmosphereX:
                Class defining the Atmospheric profile for a particular forward model
            @attribute SurfaceX:
                Class defining the Surface for a particular forward model
            @attribute MeasurementX:
                Class defining the Measurement for a particular forward model
            @attribute ScatterX:
                Class defining the Scatter for a particular forward model
            @attribute CIAX:
                Class defining the CIA for a particular forward model
            @attribute SpectroscopyX:
                Class defining the Spectroscopy for a particular forward model
            @attribute StellarX:
                Class defining the Stellar for a particular forward model
            @attribute LayerX:
                Class defining the Layer for a particular forward model
            @attribute PathX:
                Class defining the Path for a particular forward model
            @attribute TelluricX:
                Class defining the Telluric for a particular forward model
            @attribute EmissionsX:
                Class defining the Emissions for a particular forward model

            Methods
            -------

            Forward Models and Jacobeans
            ##########################################

                ForwardModel_0.nemesisfm()
                ForwardModel_0.nemesisfmg()
                ForwardModel_0.nemesisSOfm()
                ForwardModel_0.nemesisSOfmg()
                ForwardModel_0.nemesisdiscfm()
                ForwardModel_0.nemesisdiscfmg()
                ForwardModel_0.nemesisLfm()
                ForwardModel_0.nemesisLfmg()
                ForwardModel_0.nemesisCfm()
                ForwardModel_0.nemesisPTfm()
                ForwardModel_0.jacobian_nemesis(nemesisSO=False)

            Mapping models into reference classes
            ##########################################

                ForwardModel_0.subprofretg()
                ForwardModel_0.subspecret()

            Path calculation and geometry
            ##########################################

                ForwardModel_0.select_Measurement()
                ForwardModel_0.select_location()
                ForwardModel_0.calc_path()
                ForwardModel_0.calc_pathg()
                ForwardModel_0.calc_path_SO()
                ForwardModel_0.calc_pathg_SO()
                ForwardModel_0.calc_path_L()
                ForwardModel_0.calc_pathg_L()

            Radiative transfer calculations
            ##########################################

                ForwardModel_0.CIRSrad()
                ForwardModel_0.CIRSradg()
                ForwardModel_0.calc_tau_cia()
                ForwardModel_0.calc_tau_dust()
                ForwardModel_0.calc_tau_gas()
                ForwardModel_0.calc_tau_rayleigh()
                ForwardModel_0.calc_brdf_matrix()

            Multiple scattering routines
            ###########################################

                ForwardModel_0.scloud11wave()
                ForwardModel_0.scloud11waveg()
                ForwardModel_0.scloud11wave_inputs()

            Analytical gradients
            ###########################################

                ForwardModel_0.append_gradient_rows()
                ForwardModel_0.map2pro_layers()
                ForwardModel_0.optical_property_jacobian()
                ForwardModel_0.hydrostatic_height_derivatives()
                ForwardModel_0.renormalise_dust_xmap()
                    
                Error checks
                ###########################################

                ForwardModel_0.check_gas_spec_atm()
        """

        

        self.runname = runname

        #Building the reference classes into the Forward Model class
        self.Atmosphere = Atmosphere
        self.Surface = Surface
        self.Measurement = Measurement
        self.Scatter = Scatter
        self.Spectroscopy = Spectroscopy
        self.CIA = CIA
        self.Stellar = Stellar
        self.Variables = Variables
        self.Layer = Layer
        self.Telluric = Telluric
        self.Emissions = Emissions
        self.adjust_hydrostat=adjust_hydrostat
        self.NCores = NCores

        #Check that the Spectroscopy class exists (as it defines the calculation wavelengths)
        if self.Spectroscopy is None:
            
            assert self.Emissions is not None, "if Spectroscopy does not exist, Emissions must exist (to define the calculation wavelengths)"

            self.Spectroscopy = ans.Spectroscopy_0()
            self.Spectroscopy.ILBL=SpectralCalculationModeEnum.LINE_BY_LINE_TABLES
            self.Spectroscopy.NG=1
            self.Spectroscopy.G_ORD = np.array([0.])
            self.Spectroscopy.DELG = np.array([1.0])
            self.Spectroscopy.NGAS=0
        
        if((self.Spectroscopy.NGAS == 0)):
            
            self.Spectroscopy.NWAVE = self.Emissions.NWAVE
            self.Spectroscopy.WAVE = self.Emissions.WAVE
        

        #Check that Scatter exists 
        if self.Scatter is not None:
            assert self.Scatter.NDUST == self.Atmosphere.NDUST, "NDUST must be the same in the Scatter and Atmosphere classes"
        else:
            assert self.Atmosphere.NDUST == 0, "if Scatter does not exist, then NDUST should be 0 in Atmosphere class"
            self.Scatter = ans.Scatter_0()

        # Check that Measurement has an instrument response function when LBL tables are used
        if self.Spectroscopy.ILBL==SpectralCalculationModeEnum.LINE_BY_LINE_TABLES:
            assert self.Measurement.FWHM != 0.0, "LINE_BY_LINE spectral calculation mode requires a non-zero Measurement_0.FWHM"
        
        if self.Spectroscopy.NGAS > 0:
            
            if not self.get_DONE_GAS_SPECTROSCOPY_DATA_WARNING_ONCE_FLAG():
                _lgr.debug('Checking atmospheric gasses have spectroscopy data.')
                should_warn = False
                
                # Test that the forward model has Spectroscopy data for each
                # gas in the atmosphere.
                if self.Spectroscopy.ILBL==SpectralCalculationModeEnum.K_TABLES:
                    spect_table_type_str = 'k-table'
                    #spect_table_type_str_pad = ' '*(22-len(spect_table_type_str))
                    spect_legacy_filename = f'{self.runname}.kls'
                elif self.Spectroscopy.ILBL==SpectralCalculationModeEnum.LINE_BY_LINE_TABLES:
                    spect_table_type_str = 'line-by-line-table'
                    spect_legacy_filename = f'{self.runname}.lls'
                elif self.Spectroscopy.ILBL==SpectralCalculationModeEnum.LINE_BY_LINE_RUNTIME:
                    spect_table_type_str = 'line-by-line-runtime'
                    spect_legacy_filename = '[NO LEGACY LINE-BY-LINE RUNTIME FILE]'
                else:
                    raise RuntimeError(f'Unknown SpectralCalculationMode: {self.Spectroscopy.ILBL}.')
                #spect_table_type_str_pad = ' '*(22-len(spect_table_type_str))
                
                atmos_gas_specifiers = tuple((gas_id, iso_id) for gas_id, iso_id in zip(self.Atmosphere.ID, self.Atmosphere.ISO))
                spect_gas_specifiers = tuple((gas_id, iso_id) for gas_id, iso_id in zip(self.Spectroscopy.ID, self.Spectroscopy.ISO))
                
                warning_lines = [
                    'Not all atmospheric gasses have spectroscopy data.',
                    '# WARNING #########################################################################',
                    '',
                    'The following atmospheric gasses ARE NOT PRESENT in the spectroscopy data and WILL NOT CONTRIBUTE TO OPACITY:',
                    '',
                ]
                for gas_spec in atmos_gas_specifiers:
                    if gas_spec not in spect_gas_specifiers:
                        should_warn = True
                        warning_lines.append(
                            f'    {archnemesis.enum.GasEnum(gas_spec[0]).name} (id {gas_spec[0]}) isotopologue {gas_spec[1]}'
                        )
                
                if should_warn:
                    warning_lines.extend([
                         '',
                        f'To deactivate this warning place a path to a {spect_table_type_str} file for these gasses in one of the following locations (depending upon your input file type):',
                         '',
                         '    [HDF5 Input]',
                        f'        In the "{self.runname}.h5" file, add an entry to "/Spectroscopy/LOCATION"',
                         '        and update "/Spectroscopy/NGAS" appropriately.',
                         '',
                         '    [LEGACY Input]',
                        f'        Add an entry to the "{spect_legacy_filename}" file.',
                         '',
                         '# END WARNING #####################################################################',
                    ])
                    _lgr.debug('\n'.join(warning_lines))
                    self.set_DONE_GAS_SPECTROSCOPY_DATA_WARNING_ONCE_FLAG()
            
            
        

        #Creating extra class to hold the variables class in each permutation of the Jacobian Matrix
        self.Variables1 = deepcopy(Variables)
        

        #Creating extra classes to store the parameters for a particular forward model
        self.AtmosphereX = deepcopy(Atmosphere)
        self.SurfaceX = deepcopy(Surface)
        self.MeasurementX = deepcopy(Measurement)
        self.ScatterX = deepcopy(self.Scatter)
        self.SpectroscopyX = deepcopy(self.Spectroscopy)
        self.CIAX = deepcopy(CIA)
        self.StellarX = deepcopy(Stellar)
        self.LayerX = deepcopy(Layer)
        self.TelluricX = deepcopy(Telluric)
        self.EmissionsX = deepcopy(Emissions)
        self.PathX = None

        #Intermediate derivatives of the analytical Jacobian (nemesisfmg and the other gradient forward models)
        self.optical_gradients = None   #List of the optical property derivatives of the models that change the aerosol
                                        #optical properties (set to a list only while nemesisfmg calls subprofretg; see
                                        #optical_property_jacobian for the format of each record)
        self.dTAUGAS_DLNP = None        #(NWAVE,NG,NLAY) d TAUGAS / d ln(PRESS) of each layer
        self.dTAURAY = None             #(NWAVE,NLAY,NVMR) d TAURAY / d AMOUNT of each gas
        self.dTAUCLSCAT = None          #(NWAVE,NLAY,NDUST) d (aerosol scattering optical depth) / d CONT
        self.extra_rows = None          #Extra rows of the optical depth derivatives in CIRSrad (append_gradient_rows)
        self.dSPEC_PRESS = None         #(NWAVE,NLAYIN,NPATH) d SPEC / d ln(PRESS) of each layer
        self.dSPEC_DELH = None          #(NWAVE,NLAYIN,NPATH) d SPEC / d ln(DELH) of each layer
        self.dSPEC_KEXT = None          #(NWAVE,NPOP,NPATH) d SPEC / d (extinction cross section) of each population
        self.dSPEC_KSCA = None          #(NWAVE,NPOP,NPATH) d SPEC / d (scattering cross section) of each population
        self.dSPEC_PHASE = None         #(NPATH,NWAVE,NDUST,NF+1,2,NMU,NMU) d SPEC / d (phase matrices)

        #Threads used by the multiple scattering calculation (groups of wavelengths in parallel); jacobian_nemesis sets
        #it to NCores for the analytical part of the Jacobian
        self.scattering_threads = 1

    ###############################################################################################
    ###############################################################################################
    # CALCULATIONS OF FORWARD MODELS AND JACOBEANS
    ###############################################################################################
    ###############################################################################################

    ###############################################################################################

    def init_for_geometry_and_averaging_point(self, IGEOM : int = 0, IAV : int = 0):
        #Calculating new wave array            
        #Selecting the relevant Measurement
        self.Measurement.build_ils(IGEOM=IGEOM if IGEOM is not None else 0)
        wavecalc_min,wavecalc_max = self.Measurement.calc_wave_range(apply_doppler=True,IGEOM=IGEOM)
            
        #Reading tables in the required wavelength range
        self.SpectroscopyX = deepcopy(self.Spectroscopy)
        if self.SpectroscopyX.NGAS>0:
            self.SpectroscopyX.read_tables(wavemin=wavecalc_min,wavemax=wavecalc_max)

        self.LayerX.DUST_UNITS_FLAG = self.AtmosphereX.DUST_UNITS_FLAG

        if IGEOM is not None and IAV is not None:
            #Updating the required parameters based on the current geometry
            if self.MeasurementX.EMISS_ANG[IGEOM,IAV]>=0.0:
                self.ScatterX.SOL_ANG = self.MeasurementX.SOL_ANG[IGEOM,IAV]
                self.ScatterX.EMISS_ANG = self.MeasurementX.EMISS_ANG[IGEOM,IAV]
                self.ScatterX.AZI_ANG = self.MeasurementX.AZI_ANG[IGEOM,IAV]
            else:
                self.ScatterX.SOL_ANG = self.MeasurementX.TANHE[IGEOM,IAV]
                self.ScatterX.EMISS_ANG = self.MeasurementX.EMISS_ANG[IGEOM,IAV]
        
        return self

    def select_nemesis_fm(
            self,
            nemesisSO : bool = False,
            nemesisL : bool = False,
            nemesisdisc : bool = False,
            nemesisPT : bool = False,
            nemesisC : bool = False,
            analytical_gradient : bool = False,
            **kwargs: Any,
    ) -> Callable[[],np.ndarray] | Callable[[],tuple[np.ndarray,np.ndarray]]:
        """
            Selects the correct method to calculate the nemesis forward model based on passed flags.
        """
        method = None

        if nemesisSO:
            method = self.nemesisSOfmg if analytical_gradient else self.nemesisSOfm
        elif nemesisL:
            method = self.nemesisLfmg if analytical_gradient else self.nemesisLfm
        elif nemesisdisc:
            method = self.nemesisdiscfmg if analytical_gradient else self.nemesisdiscfm
        elif nemesisPT:
            method = self.nemesisPTfm
            kwargs["gradients"] = analytical_gradient
        elif nemesisC:
            method = self.nemesisfmg if analytical_gradient else self.nemesisCfm
        else:
            method = self.nemesisfmg if analytical_gradient else self.nemesisfm

        if method is None:
            raise RuntimeError('Could not select method to use when calculating nemesis forward model.')
        
        return partial(method, **kwargs)
        

    def nemesisfm(
            self,
            include_tau_gas=True,
            include_tau_dust=True,
            include_tau_cia=True
    ) -> np.ndarray: # [NCONV, NGEOM]

        """
            FUNCTION NAME : nemesisfm()

            DESCRIPTION : This function computes a forward model

            INPUTS : none

            OPTIONAL INPUTS:

                include_tau_gas : bool
                    If False, it will not add any opacity contributions from gases

                include_tau_cia : bool
                    If False, it will not add any opacity contributions from CIA

                include_tau_dust : bool
                    If False, it will not add any opacity contributions from aerosols

            OUTPUTS :

                SPECMOD(NCONV,NGEOM) :: Modelled spectra

            CALLING SEQUENCE:

                ForwardModel.nemesisfm()

            MODIFICATION HISTORY : Juan Alday (14/03/2022)

        """

        from copy import deepcopy
        
        #Errors and checks
        if self.Atmosphere.NLOCATIONS > 1:
            raise ValueError('error in nemesisfm :: archNEMESIS has not been setup for dealing with multiple locations yet')
            
        if self.Surface.NLOCATIONS > 1:
            raise ValueError('error in nemesisfm :: archNEMESIS has not been setup for dealing with multiple locations yet')

        self.check_gas_spec_atm()
        self.check_wave_range_consistency()
        
        SPECONV = np.zeros(self.Measurement.MEAS.shape) #Initalise the array where the spectra will be stored (NWAVE,NGEOM)
        for IGEOM in range(self.Measurement.NGEOM):

            #Calculating new wave array            
            self.Measurement.build_ils(IGEOM=IGEOM)
            wavecalc_min,wavecalc_max = self.Measurement.calc_wave_range(apply_doppler=True,IGEOM=IGEOM)

            #Reading tables in the required wavelength range
            self.SpectroscopyX = deepcopy(self.Spectroscopy)
            if self.SpectroscopyX.NGAS>0:
                self.SpectroscopyX.read_tables(wavemin=wavecalc_min,wavemax=wavecalc_max)
                self.SpectroscopyX.optimise_tables(self.Measurement,IGEOM=IGEOM,apply_doppler=True)

            #Initialise array for averaging spectra (if required by NAV>1)
            SPEC = np.zeros(self.SpectroscopyX.NWAVE)
            WGEOMTOT = 0.0
            for IAV in range(self.Measurement.NAV[IGEOM]):

                #Selecting the relevant Measurement
                self.select_Measurement(IGEOM,IAV)

                #Making copy of classes to avoid overwriting them
                self.AtmosphereX = deepcopy(self.Atmosphere)
                self.ScatterX = deepcopy(self.Scatter)
                self.StellarX = deepcopy(self.Stellar)
                self.SurfaceX = deepcopy(self.Surface)
                self.LayerX = deepcopy(self.Layer)
                self.CIAX = deepcopy(self.CIA)
                self.TelluricX = deepcopy(self.Telluric)
                #flagh2p = False

                #Updating the required parameters based on the current geometry
                if self.MeasurementX.EMISS_ANG[0,0]>=0.0:
                    self.ScatterX.SOL_ANG = self.MeasurementX.SOL_ANG[0,0]
                    self.ScatterX.EMISS_ANG = self.MeasurementX.EMISS_ANG[0,0]
                    self.ScatterX.AZI_ANG = self.MeasurementX.AZI_ANG[0,0]
                else:
                    self.ScatterX.SOL_ANG = self.MeasurementX.TANHE[0,0]
                    self.ScatterX.EMISS_ANG = self.MeasurementX.EMISS_ANG[0,0]

                #Changing the different classes taking into account the parameterisations in the state vector
                _ = self.subprofretg() # xmap
                
                #Calling gsetpat to split the new reference atmosphere and calculate the path
                self.LayerX.DUST_UNITS_FLAG = self.AtmosphereX.DUST_UNITS_FLAG
                self.calc_path()
                
                #Calling CIRSrad to perform the radiative transfer calculations
                SPEC1X = self.CIRSrad(include_tau_gas=include_tau_gas,
                                      include_tau_dust=include_tau_dust,
                                      include_tau_cia=include_tau_cia)

                if self.PathX.NPATH>1:  #If the calculation type requires several paths for a given geometry (e.g. netflux calculation)
                    SPEC1 = np.zeros((self.PathX.NPATH*self.SpectroscopyX.NWAVE,1))  #We linearise all paths into 1 measurement
                    ip = 0
                    for iPath in range(self.PathX.NPATH):
                        SPEC1[ip:ip+self.SpectroscopyX.NWAVE,0] = SPEC1X[:,iPath]
                else:
                    SPEC1 = SPEC1X

                #Averaging the spectra in case NAV>1
                if self.Measurement.NAV[IGEOM]>=1:
                    SPEC[:] = SPEC[:] + self.Measurement.WGEOM[IGEOM,IAV] * SPEC1[:,0]
                    WGEOMTOT = WGEOMTOT + self.Measurement.WGEOM[IGEOM,IAV]
                else:
                    SPEC[:] = SPEC1[:,0]

            
            #Applying the Telluric transmission if its Spectroscopy exists
            if self.TelluricX is not None:
                if self.TelluricX.Spectroscopy is not None:
                
                    #Looking for the calculation wavelengths
                    wavecalc_min_tel,wavecalc_max_tel = self.Measurement.calc_wave_range(apply_doppler=False,IGEOM=IGEOM)
                    self.TelluricX.Spectroscopy.read_tables(wavemin=wavecalc_min_tel,wavemax=wavecalc_max_tel)
                    
                    #Calculating the telluric transmission
                    WAVE_TELLURIC,TRANSMISSION_TELLURIC = self.TelluricX.calc_transmission()
                
                    #Interpolating the telluric transmission to the wavelengths of the planetary spectrum
                    wavecorr = self.MeasurementX.correct_doppler_shift(self.SpectroscopyX.WAVE)
                    TRANSMISSION_TELLURICx = np.interp(wavecorr,WAVE_TELLURIC,TRANSMISSION_TELLURIC)
                    
                    #Applying the telluric transmission to the planetary spectrum
                    SPEC *= TRANSMISSION_TELLURICx
                
            
            #Convolving the spectra with the Instrument line shape or integrating over filter function
            if self.Measurement.IFORM == SpectraUnitEnum.Integrated_radiance:
                
                #Integrating the radiance over the filter function
                SPECONV[0:self.Measurement.NCONV[IGEOM],IGEOM] = self.Measurement.integrate_filter(self.SpectroscopyX.WAVE,SPEC,IGEOM=IGEOM)
                
            else:
                
                #Convolving the spectra with the Instrument line shape
                if self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.K_TABLES: #k-tables
                    if os.path.exists(self.runname+'.fwh')==True:
                        FWHMEXIST=self.runname
                    else:
                        FWHMEXIST=''

                    SPECONV1 = self.Measurement.conv(self.SpectroscopyX.WAVE,SPEC,IGEOM=IGEOM,FWHMEXIST=FWHMEXIST)

                elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_TABLES: #LBL-tables
                    SPECONV1 = self.Measurement.lblconv(self.SpectroscopyX.WAVE,SPEC,IGEOM=IGEOM)

                elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_RUNTIME: #LBL-runtime calculations
                    SPECONV1 = self.Measurement.lblconv(self.SpectroscopyX.WAVE,SPEC,IGEOM=IGEOM)

                SPECONV[0:self.Measurement.NCONV[IGEOM],IGEOM] = SPECONV1[0:self.Measurement.NCONV[IGEOM]]
                

        #Applying any changes to the computed spectra required by the state vector
        dSPECONV = np.zeros((self.Measurement.NCONV.max(),self.Measurement.NGEOM,self.Variables.NX))
        SPECONV,dSPECONV = self.subspecret(SPECONV,dSPECONV)

        #Normalising measurement to a given wavelength if required
        for IGEOM in range(self.Measurement.NGEOM):
            if self.Measurement.IFORM == SpectraUnitEnum.Normalised_radiance:
                SPECONV[0:self.Measurement.NCONV[IGEOM],IGEOM] /= np.interp(self.Measurement.VNORM,self.Measurement.VCONV[0:self.Measurement.NCONV[IGEOM],IGEOM],SPECONV[0:self.Measurement.NCONV[IGEOM],IGEOM])

        return SPECONV

    ###############################################################################################

    def nemesisfmg(
            self,
            include_tau_gas=True,
            include_tau_dust=True,
            include_tau_cia=True
    ):

        """
            FUNCTION NAME : nemesisfmg()

            DESCRIPTION : This function computes a forward model and the analytical gradients

            INPUTS :

                runname :: Name of the Nemesis run
                Variables :: Python class defining the parameterisations and state vector
                Measurement :: Python class defining the measurements
                Atmosphere :: Python class defining the reference atmosphere
                Spectroscopy :: Python class defining the parameters required for the spectroscopic calculations
                Scatter :: Python class defining the parameters required for scattering calculations
                Stellar :: Python class defining the stellar spectrum
                Surface :: Python class defining the surface
                Layer :: Python class defining the layering scheme to be applied in the calculations

            OPTIONAL INPUTS: none

            OUTPUTS :

                SPECMOD(NCONV,NGEOM) :: Modelled spectra
                dSPECMOD(NCONV,NGEOM,NX) :: Gradients of the spectra in each geometry with respect to the elements
                                            in the state vector

            CALLING SEQUENCE:

                nemesisfmg(runname,Variables,Measurement,Atmosphere,Spectroscopy,Scatter,Stellar,Surface,CIA,Layer)

            MODIFICATION HISTORY : Juan Alday (25/07/2021)

        """

        from copy import deepcopy
        
        #Errors and checks
        if self.Atmosphere.NLOCATIONS > 1:
            raise ValueError('error in nemesisfm :: archNEMESIS has not been setup for dealing with multiple locations yet')
            
        if self.Surface.NLOCATIONS > 1:
            raise ValueError('error in nemesisfm :: archNEMESIS has not been setup for dealing with multiple locations yet')

        self.check_gas_spec_atm()
        self.check_wave_range_consistency()
        
        #Estimating the number of calculations that will need to be computed to model the spectra
        #included in the Measurement class (taking into account al geometries and averaging points)
        #NCALC = np.sum(self.Measurement.NAV)
        SPECONV = np.zeros(self.Measurement.MEAS.shape) #Initalise the array where the spectra will be stored (NWAVE,NGEOM)
        dSPECONV = np.zeros((self.Measurement.NCONV.max(),self.Measurement.NGEOM,self.Variables.NX)) #Initalise the array where the gradients will be stored (NWAVE,NGEOM,NX)
        for IGEOM in range(self.Measurement.NGEOM):

            #Calculating new wave array            
            self.Measurement.build_ils(IGEOM=IGEOM)
            wavecalc_min,wavecalc_max = self.Measurement.calc_wave_range(apply_doppler=True,IGEOM=IGEOM)
                
            #Reading tables in the required wavelength range
            self.SpectroscopyX = deepcopy(self.Spectroscopy)
            if self.SpectroscopyX.NGAS>0:
                self.SpectroscopyX.read_tables(wavemin=wavecalc_min,wavemax=wavecalc_max)
                self.SpectroscopyX.optimise_tables(self.Measurement,IGEOM=IGEOM,apply_doppler=True)

            #Initialise array for averaging spectra (if required by NAV>1)
            SPEC = np.zeros(self.SpectroscopyX.NWAVE)
            dSPEC = np.zeros((self.SpectroscopyX.NWAVE,self.Variables.NX))
            WGEOMTOT = 0.0
            for IAV in range(self.Measurement.NAV[IGEOM]):

                #Selecting the relevant Measurement
                self.select_Measurement(IGEOM,IAV)

                #Making copy of classes to avoid overwriting them
                self.AtmosphereX = deepcopy(self.Atmosphere)
                self.ScatterX = deepcopy(self.Scatter)
                self.StellarX = deepcopy(self.Stellar)
                self.SurfaceX = deepcopy(self.Surface)
                self.LayerX = deepcopy(self.Layer)
                self.CIAX = deepcopy(self.CIA)
                self.TelluricX = deepcopy(self.Telluric)
                #flagh2p = False

                #Updating the required parameters based on the current geometry
                if self.MeasurementX.EMISS_ANG[0,0]>=0.0:
                    self.ScatterX.SOL_ANG = self.MeasurementX.SOL_ANG[0,0]
                    self.ScatterX.EMISS_ANG = self.MeasurementX.EMISS_ANG[0,0]
                    self.ScatterX.AZI_ANG = self.MeasurementX.AZI_ANG[0,0]
                else:
                    self.ScatterX.SOL_ANG = self.MeasurementX.TANHE[0,0]
                    self.ScatterX.EMISS_ANG = self.MeasurementX.EMISS_ANG[0,0]

                #Changing the different classes taking into account the parameterisations in the state vector
                #Models that change the optical properties of the aerosols add their derivatives to optical_gradients
                self.optical_gradients = []
                xmap = self.subprofretg()
                
                self.LayerX.DUST_UNITS_FLAG = self.AtmosphereX.DUST_UNITS_FLAG

                #Calling gsetpat to split the new reference atmosphere and calculate the path
                self.calc_pathg()

                #Calling CIRSrad to perform the radiative transfer calculations
                #SPEC1,dSPEC3,dTSURF = CIRSradg(self.runname,self.Variables,self.MeasurementX,self.AtmosphereX,self.SpectroscopyX,self.ScatterX,self.StellarX,self.SurfaceX,self.CIAX,self.LayerX,self.PathX)
                SPEC1,dSPEC3,dTSURF = self.CIRSrad(
                    include_tau_gas=include_tau_gas,
                    include_tau_dust=include_tau_dust,
                    include_tau_cia=include_tau_cia,
                    return_grad=True
                )
    

                #Mapping the gradients from Layer properties to Profile properties
                _lgr.info('Mapping gradients from Layer to Profile')
                dSPEC2 = self.map2pro_layers(dSPEC3, xmap)
                del dSPEC3

                #Mapping the gradients from Profile properties to elements in state vector
                _lgr.info('Mapping gradients from Profile to State Vector')
                dSPEC1 = map2xvec(dSPEC2,self.SpectroscopyX.NWAVE,self.AtmosphereX.NVMR,self.AtmosphereX.NDUST,self.AtmosphereX.NP,self.PathX.NPATH,self.Variables.NX,self.renormalise_dust_xmap(xmap))
                #(NWAVE,NPATH,NX)
                del dSPEC2

                #Adding the temperature surface gradient if required
                if self.Variables.JSURF>=0:
                    dSPEC1[:,0,self.Variables.JSURF] = dTSURF[:,0]

                #Adding the gradients with respect to the parameters of the models of the aerosol optical properties
                dSPEC1 += self.optical_property_jacobian()
                self.optical_gradients = None

                #Averaging the spectra in case NAV>1
                if self.Measurement.NAV[IGEOM]>=1:
                    SPEC[:] = SPEC[:] + self.Measurement.WGEOM[IGEOM,IAV] * SPEC1[:,0]
                    dSPEC[:,:] = dSPEC[:,:] + self.Measurement.WGEOM[IGEOM,IAV] * dSPEC1[:,0,:]
                    WGEOMTOT = WGEOMTOT + self.Measurement.WGEOM[IGEOM,IAV]
                else:
                    SPEC[:] = SPEC1[:,0]
                    dSPEC[:,:] = dSPEC1[:,0,:]

            #Applying the Telluric transmission if its Spectroscopy exists
            if self.TelluricX is not None:
                if self.TelluricX.Spectroscopy is not None:
                                         
                    #Looking for the calculation wavelengths
                    wavecalc_min_tel,wavecalc_max_tel = self.Measurement.calc_wave_range(apply_doppler=False,IGEOM=IGEOM)
                    self.TelluricX.Spectroscopy.read_tables(wavemin=wavecalc_min_tel,wavemax=wavecalc_max_tel)
                    
                    #Calculating the telluric transmission
                    WAVE_TELLURIC,TRANSMISSION_TELLURIC = self.TelluricX.calc_transmission()
                
                    #Interpolating the telluric transmission to the wavelengths of the planetary spectrum 
                    wavecorr = self.MeasurementX.correct_doppler_shift(self.SpectroscopyX.WAVE)
                    TRANSMISSION_TELLURICx = np.interp(wavecorr,WAVE_TELLURIC,TRANSMISSION_TELLURIC)
                    
                    #Applying the telluric transmission to the planetary spectrum
                    SPEC *= TRANSMISSION_TELLURICx
                    dSPEC[:,:] = (dSPEC[:,:].T * TRANSMISSION_TELLURICx).T 

 
            #Convolving the spectra with the Instrument line shape or integrating over filter function
            if self.Measurement.IFORM == SpectraUnitEnum.Integrated_radiance:
                
                #Integrating the radiance over the filter function
                SPECONV1,dSPECONV1 = self.Measurement.integrate_filterg(self.SpectroscopyX.WAVE,SPEC,dSPEC,IGEOM=IGEOM)
                
            else:
            
                #Convolving the spectra with the Instrument line shape
            
                if self.Spectroscopy.ILBL == SpectralCalculationModeEnum.K_TABLES: #k-tables

                    if os.path.exists(self.runname+'.fwh')==True:
                        FWHMEXIST=self.runname
                    else:
                        FWHMEXIST=''

                    SPECONV1,dSPECONV1 = self.Measurement.convg(self.SpectroscopyX.WAVE,SPEC,dSPEC,IGEOM=IGEOM,FWHMEXIST=FWHMEXIST)

                elif self.Spectroscopy.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_TABLES: #LBL-tables
                    SPECONV1,dSPECONV1 = self.Measurement.lblconvg(self.SpectroscopyX.WAVE,SPEC,dSPEC,IGEOM=IGEOM)

                elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_RUNTIME: #LBL-runtime calculations
                    SPECONV1,dSPECONV1 = self.Measurement.lblconvg(self.SpectroscopyX.WAVE,SPEC,dSPEC,IGEOM=IGEOM)

            SPECONV[0:self.Measurement.NCONV[IGEOM],IGEOM] = SPECONV1[0:self.Measurement.NCONV[IGEOM]]
            dSPECONV[0:self.Measurement.NCONV[IGEOM],IGEOM,:] = dSPECONV1[0:self.Measurement.NCONV[IGEOM],:]

        #Applying any changes to the spectra required by the state vector
        SPECONV,dSPECONV = self.subspecret(SPECONV,dSPECONV)

        return SPECONV,dSPECONV

    ###############################################################################################

    def nemesisSOfm(
            self,
            include_tau_gas=True,
            include_tau_dust=True,
            include_tau_cia=True
    ):

        """
            FUNCTION NAME : nemesisSOfm()

            DESCRIPTION : This function computes a forward model for a solar occultation observation

            INPUTS : none

            OPTIONAL INPUTS: none

            OUTPUTS :

                SPECMOD(NCONV,NGEOM) :: Modelled spectra

            CALLING SEQUENCE:

                ForwardModel.nemesisSOfm()

            MODIFICATION HISTORY : Juan Alday (25/07/2021)

        """

        #from scipy import interpolate
        from copy import deepcopy

        #First we change the reference atmosphere taking into account the parameterisations in the state vector
        self.Variables1 = deepcopy(self.Variables)
        self.MeasurementX = deepcopy(self.Measurement)
        self.AtmosphereX = deepcopy(self.Atmosphere)
        self.ScatterX = deepcopy(self.Scatter)
        self.StellarX = deepcopy(self.Stellar)
        self.SurfaceX = deepcopy(self.Surface)
        self.LayerX = deepcopy(self.Layer)
        self.SpectroscopyX = deepcopy(self.Spectroscopy)
        self.CIAX = deepcopy(self.CIA)
        #flagh2p = False

        #Errors and checks
        self.check_gas_spec_atm()
        self.check_wave_range_consistency()
        
        if self.MeasurementX.NORDERS_AOTF is not None:
            
            _lgr.info('Calculating forward models for each of the diffraction orders to reconstruct AOTF filter function')
            
            vconv_orig = deepcopy(self.MeasurementX.VCONV)
            
            SPECONV_combined = np.zeros((self.MeasurementX.NCONV.max(),self.MeasurementX.NGEOM))
            for iorder in range(self.MeasurementX.NORDERS_AOTF):
                _lgr.info(f'Calculating forward model for diffraction order {iorder+1} of {self.MeasurementX.NORDERS_AOTF}')

                self.SpectroscopyX = deepcopy(self.Spectroscopy)
                self.MeasurementX.edit_VCONV(self.MeasurementX.VCONV_AOTF[:,:,iorder])
                if self.MeasurementX.FWHM<0.0:
                    self.MeasurementX.NFIL = self.MeasurementX.NFIL_AOTF[:,iorder]
                    self.MeasurementX.VFIL = self.MeasurementX.VFIL_AOTF[:,:,iorder]
                    self.MeasurementX.AFIL = self.MeasurementX.AFIL_AOTF[:,:,iorder]

                _lgr.info(f'Spectral range = {self.MeasurementX.VCONV.min()} to {self.MeasurementX.VCONV.max()}')

                #Defining spectral range         
                self.MeasurementX.build_ils(IGEOM=0)
                wavecalc_min,wavecalc_max = self.MeasurementX.calc_wave_range(apply_doppler=True,IGEOM=None)

                #Reading tables in the required wavelength range
                if self.SpectroscopyX.NGAS>0:
                    self.SpectroscopyX.read_tables(wavemin=wavecalc_min,wavemax=wavecalc_max)
                    self.SpectroscopyX.optimise_tables(self.Measurement,apply_doppler=True)

                #Setting up flag not to re-compute levels based on hydrostatic equilibrium (unless pressure or tangent altitude are retrieved)
                self.adjust_hydrostat = False

                #Mapping variables into different classes
                _ = self.subprofretg() # xmap

                #Calculating the atmospheric paths
                self.LayerX.DUST_UNITS_FLAG = self.AtmosphereX.DUST_UNITS_FLAG
                self.calc_path_SO()

                BASEH_TANHE = np.zeros(self.PathX.NPATH)
                for i in range(self.PathX.NPATH):
                    BASEH_TANHE[i] = self.LayerX.BASEH[self.PathX.LAYINC[int(self.PathX.NLAYIN[i]/2),i]]/1.0e3

                #Calling CIRSrad to calculate the spectra
                SPECOUT = self.CIRSrad(
                    include_tau_gas=include_tau_gas,
                    include_tau_dust=include_tau_dust,
                    include_tau_cia=include_tau_cia
                )

                #Interpolating the spectra to the correct altitudes defined in Measurement
                SPECMOD = np.zeros([self.SpectroscopyX.NWAVE,self.MeasurementX.NGEOM])
                for i in range(self.MeasurementX.NGEOM):

                    #Find altitudes above and below the actual tangent height
                    ibase = np.argmin(np.abs(BASEH_TANHE-self.MeasurementX.TANHE[i]))
                    base0 = BASEH_TANHE[ibase]/1.0e3
                    if base0<=self.MeasurementX.TANHE[i]:
                        ibasel = ibase
                        ibaseh = ibase + 1
                    else:
                        ibasel = ibase - 1
                        ibaseh = ibase

                    if ibaseh>self.PathX.NPATH-1:
                        SPECMOD[:,i] = SPECOUT[:,ibasel]
                    else:
                        fhl = (self.MeasurementX.TANHE[i]-BASEH_TANHE[ibasel])/(BASEH_TANHE[ibaseh]-BASEH_TANHE[ibasel])
                        fhh = (BASEH_TANHE[ibaseh]-self.MeasurementX.TANHE[i])/(BASEH_TANHE[ibaseh]-BASEH_TANHE[ibasel])

                        SPECMOD[:,i] = SPECOUT[:,ibasel]*(1.-fhl) + SPECOUT[:,ibaseh]*(1.-fhh)

                #Convolving the spectrum with the instrument line shape
                _lgr.info('Convolving spectra and gradients with instrument line shape')
                if self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.K_TABLES:
                    SPECONV = self.MeasurementX.conv(self.SpectroscopyX.WAVE,SPECMOD,IGEOM='All')
                elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_TABLES:
                    SPECONV = self.MeasurementX.lblconv(self.SpectroscopyX.WAVE,SPECMOD,IGEOM='All')
                elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_RUNTIME: #LBL-runtime calculations
                    SPECONV = self.Measurement.lblconv(self.SpectroscopyX.WAVE,SPECMOD,IGEOM='All')

                #Applying AOTF weights to combine the different diffraction orders
                SPECONV_combined += (SPECONV * self.MeasurementX.TRANS_AOTF[:,:,iorder])

                #Restoring original convolution wavelengths
                self.MeasurementX.edit_VCONV(vconv_orig)

            #Normalising by the total AOTF weights
            SPECONV = (SPECONV_combined / np.sum(self.MeasurementX.TRANS_AOTF,axis=2))

            #Applying any changes to the spectra required by the state vector
            dSPECONV = np.zeros([self.MeasurementX.NCONV.max(),self.MeasurementX.NGEOM,self.Variables.NX])
            SPECONV,dSPECONV = self.subspecret(SPECONV,dSPECONV)

        else:
            
            _lgr.info('Calculating forward model for solar occultation observation')
        
            #Defining spectral range         
            self.Measurement.build_ils(IGEOM=0) 
            wavecalc_min,wavecalc_max = self.Measurement.calc_wave_range(apply_doppler=True,IGEOM=None)
                
            #Reading tables in the required wavelength range
            if self.SpectroscopyX.NGAS>0:
                self.SpectroscopyX.read_tables(wavemin=wavecalc_min,wavemax=wavecalc_max)
                self.SpectroscopyX.optimise_tables(self.Measurement,apply_doppler=True)

            #Setting up flag not to re-compute levels based on hydrostatic equilibrium (unless pressure or tangent altitude are retrieved)
            self.adjust_hydrostat = False

            #Mapping variables into different classes
            _ = self.subprofretg() # xmap

            #Calculating the atmospheric paths
            self.LayerX.DUST_UNITS_FLAG = self.AtmosphereX.DUST_UNITS_FLAG
            self.calc_path_SO()
            BASEH_TANHE = np.zeros(self.PathX.NPATH)
            for i in range(self.PathX.NPATH):
                BASEH_TANHE[i] = self.LayerX.BASEH[self.PathX.LAYINC[int(self.PathX.NLAYIN[i]/2),i]]/1.0e3

            #Calling CIRSrad to calculate the spectra
            SPECOUT = self.CIRSrad(
                include_tau_gas=include_tau_gas,
                include_tau_dust=include_tau_dust,
                include_tau_cia=include_tau_cia
            )

            #Interpolating the spectra to the correct altitudes defined in Measurement
            SPECMOD = np.zeros([self.SpectroscopyX.NWAVE,self.MeasurementX.NGEOM])
            for i in range(self.MeasurementX.NGEOM):

                #Find altitudes above and below the actual tangent height
                ibase = np.argmin(np.abs(BASEH_TANHE-self.MeasurementX.TANHE[i]))
                base0 = BASEH_TANHE[ibase]/1.0e3
                if base0<=self.MeasurementX.TANHE[i]:
                    ibasel = ibase
                    ibaseh = ibase + 1
                else:
                    ibasel = ibase - 1
                    ibaseh = ibase

                if ibaseh>self.PathX.NPATH-1:
                    SPECMOD[:,i] = SPECOUT[:,ibasel]
                else:
                    fhl = (self.MeasurementX.TANHE[i]-BASEH_TANHE[ibasel])/(BASEH_TANHE[ibaseh]-BASEH_TANHE[ibasel])
                    fhh = (BASEH_TANHE[ibaseh]-self.MeasurementX.TANHE[i])/(BASEH_TANHE[ibaseh]-BASEH_TANHE[ibasel])

                    SPECMOD[:,i] = SPECOUT[:,ibasel]*(1.-fhl) + SPECOUT[:,ibaseh]*(1.-fhh)


            #Convolving the spectrum with the instrument line shape
            _lgr.info('Convolving spectra and gradients with instrument line shape')
            if self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.K_TABLES:
                SPECONV = self.MeasurementX.conv(self.SpectroscopyX.WAVE,SPECMOD,IGEOM='All')
            elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_TABLES:
                SPECONV = self.MeasurementX.lblconv(self.SpectroscopyX.WAVE,SPECMOD,IGEOM='All')
            elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_RUNTIME: #LBL-runtime calculations
                SPECONV = self.Measurement.lblconv(self.SpectroscopyX.WAVE,SPECMOD,IGEOM='All')

            dSPECONV = np.zeros([self.MeasurementX.NCONV.max(),self.MeasurementX.NGEOM,self.Variables.NX])

            #Applying any changes to the spectra required by the state vector
            SPECONV,dSPECONV = self.subspecret(SPECONV,dSPECONV)

        return SPECONV

    ###############################################################################################

    def nemesisSOfmg(
            self,
            include_tau_gas=True,
            include_tau_dust=True,
            include_tau_cia=True
    ):

        """
            FUNCTION NAME : nemesisSOfmg()

            DESCRIPTION : This function computes a forward model for a solar occultation observation and the gradients
                       of the transmission spectrum with respect to the elements in the state vector

            INPUTS :

                runname :: Name of the Nemesis run
                Variables :: Python class defining the parameterisations and state vector
                Measurement :: Python class defining the measurements
                Atmosphere :: Python class defining the reference atmosphere
                Spectroscopy :: Python class defining the parameters required for the spectroscopic calculations
                Scatter :: Python class defining the parameters required for scattering calculations
                Stellar :: Python class defining the stellar spectrum
                Surface :: Python class defining the surface
                CIA :: Python class defining the Collision-Induced-Absorption cross-sections
                Layer :: Python class defining the layering scheme to be applied in the calculations

            OPTIONAL INPUTS: none

            OUTPUTS :

                SPECMOD(NCONV,NGEOM) :: Modelled spectra
                dSPECMOD(NCONV,NGEOM,NX) :: Derivatives of each spectrum in each geometry with
                                        respect to the elements of the state vector

            CALLING SEQUENCE:

                nemesisSOfmg(runname,Variables,Measurement,Atmosphere,Spectroscopy,Scatter,Stellar,Surface,CIA,Layer)

            MODIFICATION HISTORY : Juan Alday (25/07/2021)

        """

        #from scipy import interpolate
        from copy import deepcopy

        #First we change the reference atmosphere taking into account the parameterisations in the state vector
        self.Variables1 = deepcopy(self.Variables)
        self.MeasurementX = deepcopy(self.Measurement)
        self.AtmosphereX = deepcopy(self.Atmosphere)
        self.ScatterX = deepcopy(self.Scatter)
        self.StellarX = deepcopy(self.Stellar)
        self.SurfaceX = deepcopy(self.Surface)
        self.LayerX = deepcopy(self.Layer)
        self.SpectroscopyX = deepcopy(self.Spectroscopy)
        self.CIAX = deepcopy(self.CIA)
        #flagh2p = False

        #Errors and checks
        self.check_gas_spec_atm()
        self.check_wave_range_consistency()
        
        if self.MeasurementX.NORDERS_AOTF is not None:
            
            _lgr.info('Calculating forward models for each of the diffraction orders to reconstruct AOTF filter function')
            
            vconv_orig = deepcopy(self.MeasurementX.VCONV)
            
            SPECONV_combined = np.zeros((self.MeasurementX.NCONV.max(),self.MeasurementX.NGEOM))
            dSPECONV_combined = np.zeros((self.MeasurementX.NCONV.max(),self.MeasurementX.NGEOM,self.Variables.NX))
            
            for iorder in range(self.MeasurementX.NORDERS_AOTF):
                
                _lgr.info(f'Calculating forward model for diffraction order {iorder+1} of {self.MeasurementX.NORDERS_AOTF}')

                self.SpectroscopyX = deepcopy(self.Spectroscopy)

                self.MeasurementX.edit_VCONV(self.MeasurementX.VCONV_AOTF[:,:,iorder])
                if self.MeasurementX.FWHM<0.0:
                    self.MeasurementX.NFIL = self.MeasurementX.NFIL_AOTF[:,iorder]
                    self.MeasurementX.VFIL = self.MeasurementX.VFIL_AOTF[:,:,iorder]
                    self.MeasurementX.AFIL = self.MeasurementX.AFIL_AOTF[:,:,iorder]
        
                #Defining spectral range         
                self.MeasurementX.build_ils(IGEOM=0) 
                wavecalc_min,wavecalc_max = self.MeasurementX.calc_wave_range(apply_doppler=True,IGEOM=None)
                    
                #Reading tables in the required wavelength range
                if self.SpectroscopyX.NGAS>0:
                    self.SpectroscopyX.read_tables(wavemin=wavecalc_min,wavemax=wavecalc_max)
                    self.SpectroscopyX.optimise_tables(self.Measurement,apply_doppler=True)

                #Setting up flag not to re-compute levels based on hydrostatic equilibrium (unless pressure or tangent altitude are retrieved)
                self.adjust_hydrostat = False

                #Mapping variables into different classes
                xmap = self.subprofretg()

                #Calculating the atmospheric paths
                self.calc_pathg_SO()
                BASEH_TANHE = np.zeros(self.PathX.NPATH)
                for i in range(self.PathX.NPATH):
                    BASEH_TANHE[i] = self.LayerX.BASEH[self.PathX.LAYINC[int(self.PathX.NLAYIN[i]/2),i]]/1.0e3


                #Calling CIRSrad to calculate the spectra
                _lgr.info('Running CIRSradg')
                SPECOUT,dSPECOUT2,dTSURF = self.CIRSrad(
                    include_tau_gas=include_tau_gas,
                    include_tau_dust=include_tau_dust,
                    include_tau_cia=include_tau_cia,
                    return_grad=True
                )
    

                #Mapping the gradients from Layer properties to Profile properties
                _lgr.info('Mapping gradients from Layer to Profile')
                dSPECOUT1 = self.map2pro_layers(dSPECOUT2, xmap)
                #(NWAVE,NVMR+2+NDUST,NPRO,NPATH)
                del dSPECOUT2

                #Mapping the gradients from Profile properties to elements in state vector
                _lgr.info('Mapping gradients from Profile to State Vector')
                dSPECOUT = map2xvec(dSPECOUT1,self.SpectroscopyX.NWAVE,self.AtmosphereX.NVMR,self.AtmosphereX.NDUST,self.AtmosphereX.NP,self.PathX.NPATH,self.Variables.NX,self.renormalise_dust_xmap(xmap))
                #(NWAVE,NPATH,NX)
                del dSPECOUT1

                #Interpolating the spectra to the correct altitudes defined in Measurement
                SPECMOD = np.zeros([self.SpectroscopyX.NWAVE,self.MeasurementX.NGEOM])
                dSPECMOD = np.zeros([self.SpectroscopyX.NWAVE,self.MeasurementX.NGEOM,self.Variables.NX])
                for i in range(self.MeasurementX.NGEOM):

                    #Find altitudes above and below the actual tangent height
                    ibase = np.argmin(np.abs(BASEH_TANHE-self.MeasurementX.TANHE[i]))
                    base0 = BASEH_TANHE[ibase]
                    
                    if base0<=self.MeasurementX.TANHE[i]:
                        ibasel = ibase
                        ibaseh = ibase + 1
                    else:
                        ibasel = ibase - 1
                        ibaseh = ibase

                    if ibaseh>self.PathX.NPATH-1:
                        SPECMOD[:,i] = SPECOUT[:,ibasel]
                        dSPECMOD[:,i,:] = dSPECOUT[:,ibasel,:]
                    else:
                        fhl = (self.MeasurementX.TANHE[i]-BASEH_TANHE[ibasel])/(BASEH_TANHE[ibaseh]-BASEH_TANHE[ibasel])
                        fhh = (BASEH_TANHE[ibaseh]-self.MeasurementX.TANHE[i])/(BASEH_TANHE[ibaseh]-BASEH_TANHE[ibasel])

                        SPECMOD[:,i] = SPECOUT[:,ibasel]*(1.-fhl) + SPECOUT[:,ibaseh]*(1.-fhh)
                        dSPECMOD[:,i,:] = dSPECOUT[:,ibasel,:]*(1.-fhl) + dSPECOUT[:,ibaseh,:]*(1.-fhh)

                #Convolving the spectrum with the instrument line shape
                _lgr.info('Convolving spectra and gradients with instrument line shape')
                if self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.K_TABLES:
                    SPECONV,dSPECONV = self.MeasurementX.convg(self.SpectroscopyX.WAVE,SPECMOD,dSPECMOD,IGEOM='All')
                elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_TABLES:
                    SPECONV,dSPECONV = self.MeasurementX.lblconvg(self.SpectroscopyX.WAVE,SPECMOD,dSPECMOD,IGEOM='All')
                elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_RUNTIME:
                    SPECONV,dSPECONV = self.MeasurementX.lblconvg(self.SpectroscopyX.WAVE,SPECMOD,dSPECMOD,IGEOM='All')

                #Calculating the gradients of any parameterisations involving the convolution
                dSPECONV = self.subspeconv(self.SpectroscopyX.WAVE,SPECMOD,dSPECONV)
                        
                #Applying AOTF weights to combine the different diffraction orders
                for igeom in range(self.MeasurementX.NGEOM):
                    SPECONV_combined[:,igeom] += (SPECONV[:,igeom] * self.MeasurementX.TRANS_AOTF[:,igeom,iorder])
                    dSPECONV_combined[:,igeom,:] += (dSPECONV[:,igeom,:].T * self.MeasurementX.TRANS_AOTF[:,igeom,iorder]).T
        
                #Restoring original convolution wavelengths
                self.MeasurementX.edit_VCONV(vconv_orig)

            #Normalising by the total AOTF weights
            SPECONV = np.zeros((self.MeasurementX.NCONV.max(),self.MeasurementX.NGEOM))
            dSPECONV = np.zeros((self.MeasurementX.NCONV.max(),self.MeasurementX.NGEOM,self.Variables.NX))
            for igeom in range(self.MeasurementX.NGEOM):
                
                SPECONV[:,igeom] = (SPECONV_combined[:,igeom] / np.sum(self.MeasurementX.TRANS_AOTF[:,igeom,:],axis=1))
                dSPECONV[:,igeom,:] = (dSPECONV_combined[:,igeom,:].T / np.sum(self.MeasurementX.TRANS_AOTF[:,igeom,:],axis=1)).T

            #Applying any changes to the spectra required by the state vector
            SPECONV,dSPECONV = self.subspecret(SPECONV,dSPECONV)
        
        else:
            
            _lgr.info('Calculating forward model for solar occultation observation')
        
            #Defining spectral range         
            self.Measurement.build_ils(IGEOM=0) 
            wavecalc_min,wavecalc_max = self.Measurement.calc_wave_range(apply_doppler=True,IGEOM=None)
                
            #Reading tables in the required wavelength range
            if self.SpectroscopyX.NGAS>0:
                self.SpectroscopyX.read_tables(wavemin=wavecalc_min,wavemax=wavecalc_max)
                self.SpectroscopyX.optimise_tables(self.Measurement,apply_doppler=True)

            #Setting up flag not to re-compute levels based on hydrostatic equilibrium (unless pressure or tangent altitude are retrieved)
            self.adjust_hydrostat = False

            #Mapping variables into different classes
            xmap = self.subprofretg()

            #Calculating the atmospheric paths
            self.calc_pathg_SO()
            BASEH_TANHE = np.zeros(self.PathX.NPATH)
            for i in range(self.PathX.NPATH):
                BASEH_TANHE[i] = self.LayerX.BASEH[self.PathX.LAYINC[int(self.PathX.NLAYIN[i]/2),i]]/1.0e3


            #Calling CIRSrad to calculate the spectra
            _lgr.info('Running CIRSradg')
            #SPECOUT,dSPECOUT2,dTSURF = CIRSradg(self.runname,self.Variables,self.MeasurementX,self.AtmosphereX,self.SpectroscopyX,self.ScatterX,self.StellarX,self.SurfaceX,self.CIAX,self.LayerX,self.PathX)
            SPECOUT,dSPECOUT2,dTSURF = self.CIRSrad(
                include_tau_gas=include_tau_gas,
                include_tau_dust=include_tau_dust,
                include_tau_cia=include_tau_cia,
                return_grad=True
            )
    

            #Mapping the gradients from Layer properties to Profile properties
            _lgr.info('Mapping gradients from Layer to Profile')
            dSPECOUT1 = self.map2pro_layers(dSPECOUT2, xmap)
            #(NWAVE,NVMR+2+NDUST,NPRO,NPATH)
            del dSPECOUT2

            #Mapping the gradients from Profile properties to elements in state vector
            _lgr.info('Mapping gradients from Profile to State Vector')
            dSPECOUT = map2xvec(dSPECOUT1,self.SpectroscopyX.NWAVE,self.AtmosphereX.NVMR,self.AtmosphereX.NDUST,self.AtmosphereX.NP,self.PathX.NPATH,self.Variables.NX,self.renormalise_dust_xmap(xmap))
            #(NWAVE,NPATH,NX)
            del dSPECOUT1

            #Interpolating the spectra to the correct altitudes defined in Measurement
            SPECMOD = np.zeros([self.SpectroscopyX.NWAVE,self.MeasurementX.NGEOM])
            dSPECMOD = np.zeros([self.SpectroscopyX.NWAVE,self.MeasurementX.NGEOM,self.Variables.NX])
            for i in range(self.MeasurementX.NGEOM):

                #Find altitudes above and below the actual tangent height
                ibase = np.argmin(np.abs(BASEH_TANHE-self.MeasurementX.TANHE[i]))
                base0 = BASEH_TANHE[ibase]
                
                if base0<=self.MeasurementX.TANHE[i]:
                    ibasel = ibase
                    ibaseh = ibase + 1
                else:
                    ibasel = ibase - 1
                    ibaseh = ibase

                if ibaseh>self.PathX.NPATH-1:
                    SPECMOD[:,i] = SPECOUT[:,ibasel]
                    dSPECMOD[:,i,:] = dSPECOUT[:,ibasel,:]
                else:
                    fhl = (self.MeasurementX.TANHE[i]-BASEH_TANHE[ibasel])/(BASEH_TANHE[ibaseh]-BASEH_TANHE[ibasel])
                    fhh = (BASEH_TANHE[ibaseh]-self.MeasurementX.TANHE[i])/(BASEH_TANHE[ibaseh]-BASEH_TANHE[ibasel])

                    SPECMOD[:,i] = SPECOUT[:,ibasel]*(1.-fhl) + SPECOUT[:,ibaseh]*(1.-fhh)
                    dSPECMOD[:,i,:] = dSPECOUT[:,ibasel,:]*(1.-fhl) + dSPECOUT[:,ibaseh,:]*(1.-fhh)

            #Convolving the spectrum with the instrument line shape
            _lgr.info('Convolving spectra and gradients with instrument line shape')
            if self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.K_TABLES:
                SPECONV,dSPECONV = self.MeasurementX.convg(self.SpectroscopyX.WAVE,SPECMOD,dSPECMOD,IGEOM='All')
            elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_TABLES:
                SPECONV,dSPECONV = self.MeasurementX.lblconvg(self.SpectroscopyX.WAVE,SPECMOD,dSPECMOD,IGEOM='All')
            elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_RUNTIME:
                SPECONV,dSPECONV = self.MeasurementX.lblconvg(self.SpectroscopyX.WAVE,SPECMOD,dSPECMOD,IGEOM='All')

            #Calculating the gradients of any parameterisations involving the convolution
            dSPECONV = self.subspeconv(self.SpectroscopyX.WAVE,SPECMOD,dSPECONV)
            
            #Applying any changes to the spectra required by the state vector
            SPECONV,dSPECONV = self.subspecret(SPECONV,dSPECONV)
        
        return SPECONV,dSPECONV

    ###############################################################################################

    def nemesisLfm(
            self,
            include_tau_gas=True,
            include_tau_dust=True,
            include_tau_cia=True
    ):

        """
            FUNCTION NAME : nemesisLfm()

            DESCRIPTION : This function computes a forward model for a limb geometry (thermal emission)
            
                          This forward model is optimised so that all tangent altitudes are calculated simulatneously,
                           substantially increasing the computational speed of the forward model

            INPUTS : none

            OPTIONAL INPUTS: none

            OUTPUTS :

                SPECMOD(NCONV,NGEOM) :: Modelled spectra

            CALLING SEQUENCE:

                ForwardModel.nemesisLfm()

            MODIFICATION HISTORY : Juan Alday (08/05/2025)

        """

        #from scipy import interpolate
        from copy import deepcopy

        #First we change the reference atmosphere taking into account the parameterisations in the state vector
        self.Variables1 = deepcopy(self.Variables)
        self.MeasurementX = deepcopy(self.Measurement)
        self.AtmosphereX = deepcopy(self.Atmosphere)
        self.ScatterX = deepcopy(self.Scatter)
        self.StellarX = deepcopy(self.Stellar)
        self.SurfaceX = deepcopy(self.Surface)
        self.LayerX = deepcopy(self.Layer)
        self.SpectroscopyX = deepcopy(self.Spectroscopy)
        self.CIAX = deepcopy(self.CIA)
        #flagh2p = False

        #Errors and checks
        self.check_gas_spec_atm()
        self.check_wave_range_consistency()
        
        #Defining spectral range         
        self.Measurement.build_ils(IGEOM=0) 
        wavecalc_min,wavecalc_max = self.Measurement.calc_wave_range(apply_doppler=True,IGEOM=None)
            
        #Reading tables in the required wavelength range
        if self.SpectroscopyX.NGAS>0:
            self.SpectroscopyX.read_tables(wavemin=wavecalc_min,wavemax=wavecalc_max)
            self.SpectroscopyX.optimise_tables(self.Measurement,apply_doppler=True)

        #Setting up flag not to re-compute levels based on hydrostatic equilibrium (unless pressure or tangent altitude are retrieved)
        self.adjust_hydrostat = False

        #Mapping variables into different classes
        self.subprofretg() # xmap

        #Calculating the atmospheric paths
        self.LayerX.DUST_UNITS_FLAG = self.AtmosphereX.DUST_UNITS_FLAG
        self.calc_path_L()
        BASEH_TANHE = np.zeros(self.PathX.NPATH)
        for i in range(self.PathX.NPATH):
            BASEH_TANHE[i] = self.LayerX.BASEH[self.PathX.LAYINC[int(self.PathX.NLAYIN[i]/2),i]]/1.0e3

        #Calling CIRSrad to calculate the spectra
        SPECOUT = self.CIRSrad(
            include_tau_gas=include_tau_gas,
            include_tau_dust=include_tau_dust,
            include_tau_cia=include_tau_cia
        )

        #Interpolating the spectra to the correct altitudes defined in Measurement
        SPECMOD = np.zeros([self.SpectroscopyX.NWAVE,self.MeasurementX.NGEOM])
        for i in range(self.MeasurementX.NGEOM):

            #Find altitudes above and below the actual tangent height
            ibase = np.argmin(np.abs(BASEH_TANHE-self.MeasurementX.TANHE[i]))
            base0 = BASEH_TANHE[ibase]/1.0e3
            if base0<=self.MeasurementX.TANHE[i]:
                ibasel = ibase
                ibaseh = ibase + 1
            else:
                ibasel = ibase - 1
                ibaseh = ibase

            if ibaseh>self.PathX.NPATH-1:
                SPECMOD[:,i] = SPECOUT[:,ibasel]
            else:
                fhl = (self.MeasurementX.TANHE[i]-BASEH_TANHE[ibasel])/(BASEH_TANHE[ibaseh]-BASEH_TANHE[ibasel])
                fhh = (BASEH_TANHE[ibaseh]-self.MeasurementX.TANHE[i])/(BASEH_TANHE[ibaseh]-BASEH_TANHE[ibasel])

                SPECMOD[:,i] = SPECOUT[:,ibasel]*(1.-fhl) + SPECOUT[:,ibaseh]*(1.-fhh)


        #Convolving the spectra with the Instrument line shape or integrating over filter function
        if self.MeasurementX.IFORM == SpectraUnitEnum.Integrated_radiance:
            
            #Integrating the radiance over the filter function
            _lgr.info('Integrating spectra and gradients over filter function')
            SPECONV = self.MeasurementX.integrate_filter(self.SpectroscopyX.WAVE,SPECMOD,IGEOM='All')
            
        else:
        
            #Convolving the spectrum with the instrument line shape
            _lgr.info('Convolving spectra and gradients with instrument line shape')
            if self.SpectroscopyX.ILBL==0:
                SPECONV = self.MeasurementX.conv(self.SpectroscopyX.WAVE,SPECMOD,IGEOM='All')
            elif self.SpectroscopyX.ILBL==2:
                SPECONV = self.MeasurementX.lblconv(self.SpectroscopyX.WAVE,SPECMOD,IGEOM='All')
                
        dSPECONV = np.zeros([self.MeasurementX.NCONV.max(),self.MeasurementX.NGEOM,self.Variables.NX])

        #Applying any changes to the spectra required by the state vector
        SPECONV,dSPECONV = self.subspecret(SPECONV,dSPECONV)

        return SPECONV

    ###############################################################################################

    def nemesisLfmg(
            self,
            include_tau_gas=True,
            include_tau_dust=True,
            include_tau_cia=True
    ):

        """
            FUNCTION NAME : nemesisSOfmg()

            DESCRIPTION : This function computes a forward model for a limb observation (thermal emission) and the gradients
                       of the radiance spectrum with respect to the elements in the state vector

            INPUTS :

                runname :: Name of the Nemesis run
                Variables :: Python class defining the parameterisations and state vector
                Measurement :: Python class defining the measurements
                Atmosphere :: Python class defining the reference atmosphere
                Spectroscopy :: Python class defining the parameters required for the spectroscopic calculations
                Scatter :: Python class defining the parameters required for scattering calculations
                Stellar :: Python class defining the stellar spectrum
                Surface :: Python class defining the surface
                CIA :: Python class defining the Collision-Induced-Absorption cross-sections
                Layer :: Python class defining the layering scheme to be applied in the calculations

            OPTIONAL INPUTS: none

            OUTPUTS :

                SPECMOD(NCONV,NGEOM) :: Modelled spectra
                dSPECMOD(NCONV,NGEOM,NX) :: Derivatives of each spectrum in each geometry with
                                        respect to the elements of the state vector

            CALLING SEQUENCE:

                nemesisLfmg(runname,Variables,Measurement,Atmosphere,Spectroscopy,Scatter,Stellar,Surface,CIA,Layer)

            MODIFICATION HISTORY : Juan Alday (25/07/2021)

        """

        #from scipy import interpolate
        from copy import deepcopy

        #First we change the reference atmosphere taking into account the parameterisations in the state vector
        self.Variables1 = deepcopy(self.Variables)
        self.MeasurementX = deepcopy(self.Measurement)
        self.AtmosphereX = deepcopy(self.Atmosphere)
        self.ScatterX = deepcopy(self.Scatter)
        self.StellarX = deepcopy(self.Stellar)
        self.SurfaceX = deepcopy(self.Surface)
        self.LayerX = deepcopy(self.Layer)
        self.SpectroscopyX = deepcopy(self.Spectroscopy)
        self.CIAX = deepcopy(self.CIA)
        #flagh2p = False

        #Errors and checks
        self.check_gas_spec_atm()
        self.check_wave_range_consistency()
        
        #Defining spectral range         
        self.Measurement.build_ils(IGEOM=0) 
        wavecalc_min,wavecalc_max = self.Measurement.calc_wave_range(apply_doppler=True,IGEOM=None)
            
        #Reading tables in the required wavelength range
        if self.SpectroscopyX.NGAS>0:
            self.SpectroscopyX.read_tables(wavemin=wavecalc_min,wavemax=wavecalc_max)
            self.SpectroscopyX.optimise_tables(self.Measurement,apply_doppler=True)

        #Setting up flag not to re-compute levels based on hydrostatic equilibrium (unless pressure or tangent altitude are retrieved)
        self.adjust_hydrostat = False

        #Mapping variables into different classes
        xmap = self.subprofretg()

        #Calculating the atmospheric paths
        self.calc_pathg_L()
        BASEH_TANHE = np.zeros(self.PathX.NPATH)
        for i in range(self.PathX.NPATH):
            BASEH_TANHE[i] = self.LayerX.BASEH[self.PathX.LAYINC[int(self.PathX.NLAYIN[i]/2),i]]/1.0e3


        #Calling CIRSrad to calculate the spectra
        _lgr.info('Running CIRSradg')
        #SPECOUT,dSPECOUT2,dTSURF = CIRSradg(self.runname,self.Variables,self.MeasurementX,self.AtmosphereX,self.SpectroscopyX,self.ScatterX,self.StellarX,self.SurfaceX,self.CIAX,self.LayerX,self.PathX)
        SPECOUT,dSPECOUT2,dTSURF = self.CIRSrad(
            include_tau_gas=include_tau_gas,
            include_tau_dust=include_tau_dust,
            include_tau_cia=include_tau_cia,
            return_grad=True
        )
    

        #Mapping the gradients from Layer properties to Profile properties
        _lgr.info('Mapping gradients from Layer to Profile')
        dSPECOUT1 = self.map2pro_layers(dSPECOUT2, xmap)
        #(NWAVE,NVMR+2+NDUST,NPRO,NPATH)
        del dSPECOUT2

        #Mapping the gradients from Profile properties to elements in state vector
        _lgr.info('Mapping gradients from Profile to State Vector')
        dSPECOUT = map2xvec(dSPECOUT1,self.SpectroscopyX.NWAVE,self.AtmosphereX.NVMR,self.AtmosphereX.NDUST,self.AtmosphereX.NP,self.PathX.NPATH,self.Variables.NX,self.renormalise_dust_xmap(xmap))
        #(NWAVE,NPATH,NX)
        del dSPECOUT1

        #Interpolating the spectra to the correct altitudes defined in Measurement
        SPECMOD = np.zeros([self.SpectroscopyX.NWAVE,self.MeasurementX.NGEOM])
        dSPECMOD = np.zeros([self.SpectroscopyX.NWAVE,self.MeasurementX.NGEOM,self.Variables.NX])
        for i in range(self.MeasurementX.NGEOM):

            #Find altitudes above and below the actual tangent height
            ibase = np.argmin(np.abs(BASEH_TANHE-self.MeasurementX.TANHE[i]))
            base0 = BASEH_TANHE[ibase]
            
            if base0<=self.MeasurementX.TANHE[i]:
                ibasel = ibase
                ibaseh = ibase + 1
            else:
                ibasel = ibase - 1
                ibaseh = ibase

            if ibaseh>self.PathX.NPATH-1:
                SPECMOD[:,i] = SPECOUT[:,ibasel]
                dSPECMOD[:,i,:] = dSPECOUT[:,ibasel,:]
            else:
                fhl = (self.MeasurementX.TANHE[i]-BASEH_TANHE[ibasel])/(BASEH_TANHE[ibaseh]-BASEH_TANHE[ibasel])
                fhh = (BASEH_TANHE[ibaseh]-self.MeasurementX.TANHE[i])/(BASEH_TANHE[ibaseh]-BASEH_TANHE[ibasel])

                SPECMOD[:,i] = SPECOUT[:,ibasel]*(1.-fhl) + SPECOUT[:,ibaseh]*(1.-fhh)
                dSPECMOD[:,i,:] = dSPECOUT[:,ibasel,:]*(1.-fhl) + dSPECOUT[:,ibaseh,:]*(1.-fhh)


        #Convolving the spectra with the Instrument line shape or integrating over filter function
        if self.MeasurementX.IFORM == SpectraUnitEnum.Integrated_radiance:
            
            #Integrating the radiance over the filter function
            _lgr.info('Integrating spectra and gradients over filter function')
            SPECONV,dSPECONV = self.MeasurementX.integrate_filterg(self.SpectroscopyX.WAVE,SPECMOD,dSPECMOD,IGEOM='All')
            
        else:

            #Convolving the spectrum with the instrument line shape
            _lgr.info('Convolving spectra and gradients with instrument line shape')
            if self.SpectroscopyX.ILBL==0:
                SPECONV,dSPECONV = self.MeasurementX.convg(self.SpectroscopyX.WAVE,SPECMOD,dSPECMOD,IGEOM='All')
            elif self.SpectroscopyX.ILBL==2:
                SPECONV,dSPECONV = self.MeasurementX.lblconvg(self.SpectroscopyX.WAVE,SPECMOD,dSPECMOD,IGEOM='All')

            #Calculating the gradients of any parameterisations involving the convolution
            dSPECONV = self.subspeconv(self.SpectroscopyX.WAVE,SPECMOD,dSPECONV)
        
        #Applying any changes to the spectra required by the state vector
        SPECONV,dSPECONV = self.subspecret(SPECONV,dSPECONV)
        
        return SPECONV,dSPECONV

    ###############################################################################################

    def nemesisCfm(
            self,
            include_tau_gas=True,
            include_tau_dust=True,
            include_tau_cia=True
    ):

        """
            FUNCTION NAME : nemesisCfm()

            DESCRIPTION : This function computes a forward model for an upward-looking or downward-looking 
                          instrument observing the atmosphere at different viewing angles

            INPUTS : none

            OPTIONAL INPUTS: none

            OUTPUTS :

                SPECMOD(NCONV,NGEOM) :: Modelled spectra

            CALLING SEQUENCE:

                ForwardModel.nemesisCfm()

            MODIFICATION HISTORY : Juan Alday (25/07/2021)

        """

        #from scipy import interpolate
        from copy import deepcopy

        #First we change the reference atmosphere taking into account the parameterisations in the state vector
        self.Variables1 = deepcopy(self.Variables)
        self.MeasurementX = deepcopy(self.Measurement)
        self.AtmosphereX = deepcopy(self.Atmosphere)
        self.ScatterX = deepcopy(self.Scatter)
        self.StellarX = deepcopy(self.Stellar)
        self.SurfaceX = deepcopy(self.Surface)
        self.LayerX = deepcopy(self.Layer)
        self.SpectroscopyX = deepcopy(self.Spectroscopy)
        self.CIAX = deepcopy(self.CIA)
        #flagh2p = False

        #Errors and checks
        self.check_gas_spec_atm()
        self.check_wave_range_consistency()
        
        #Defining spectral range         
        self.Measurement.build_ils(IGEOM=0) 
        wavecalc_min,wavecalc_max = self.Measurement.calc_wave_range(apply_doppler=True,IGEOM=None)
            
        #Reading tables in the required wavelength range
        if self.SpectroscopyX.NGAS>0:
            self.SpectroscopyX.read_tables(wavemin=wavecalc_min,wavemax=wavecalc_max)
            self.SpectroscopyX.optimise_tables(self.Measurement,apply_doppler=True)

        #Setting up flag not to re-compute levels based on hydrostatic equilibrium (unless pressure or tangent altitude are retrieved)
        self.adjust_hydrostat = True

        #Mapping variables into different classes
        self.subprofretg() # xmap
        
        #Selecting the first angle to calculate the path (the actual geometry will be carried with the Measurement class)
        self.ScatterX.SOL_ANG = self.MeasurementX.SOL_ANG[0,0]
        self.ScatterX.EMISS_ANG = self.MeasurementX.EMISS_ANG[0,0]
        self.ScatterX.AZI_ANG = self.MeasurementX.AZI_ANG[0,0]

        #Calculating the atmospheric paths
        self.calc_path_C()
        
        #Calling CIRSrad to calculate the spectra
        SPECOUT = self.CIRSrad(
            include_tau_gas=include_tau_gas,
            include_tau_dust=include_tau_dust,
            include_tau_cia=include_tau_cia
        )

        #Applying any changes to the spectra required by the state vector
        dSPECOUT = np.zeros([self.SpectroscopyX.NWAVE,self.MeasurementX.NGEOM,self.Variables.NX])
        SPECOUT,dSPECOUT = self.subspecret(SPECOUT,dSPECOUT)

        #Convolving the spectrum with the instrument line shape
        _lgr.info('Convolving spectra and gradients with instrument line shape')
        if self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.K_TABLES:
            SPECONV,dSPECONV = self.MeasurementX.convg(self.SpectroscopyX.WAVE,SPECOUT,dSPECOUT,IGEOM='All')
        elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_TABLES:
            SPECONV = self.MeasurementX.lblconv(self.SpectroscopyX.WAVE,SPECOUT,IGEOM='All')
        elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_RUNTIME: #LBL-runtime calculations
            SPECONV = self.MeasurementX.lblconv(self.SpectroscopyX.WAVE,SPECOUT,IGEOM='All')

        return SPECONV

    ###############################################################################################

    def nemesisdiscfm(
            self,
            include_tau_gas=True,
            include_tau_dust=True,
            include_tau_cia=True
    ):

        """
            FUNCTION NAME : nemesisdiscfm()

            DESCRIPTION : This function computes a forward model but parallelises the averaging of emission arrays for disc averages.
                            This forward model type is especially useful for observations in which the planet is not spatially resolved.
                            Therefore, for computing a forward model, the radiative transfer calculations need to be performed for 
                            several emission angles (and limb points) and then averaged to produce a disc-averaged spectrum.

            INPUTS : none

            OPTIONAL INPUTS: none

            OUTPUTS :

                SPECMOD(NCONV,NGEOM) :: Modelled spectra

            CALLING SEQUENCE:

                ForwardModel.nemesisdiscfm()

            MODIFICATION HISTORY : Zach McQueen (30/09/2025)

        """
        
        from joblib import Parallel, delayed
        from copy import deepcopy
        
        #Errors and checks
        if self.Atmosphere.NLOCATIONS > 1:
            raise ValueError('error in nemesisfm :: archNEMESIS has not been setup for dealing with multiple locations yet')
            
        if self.Surface.NLOCATIONS > 1:
            raise ValueError('error in nemesisfm :: archNEMESIS has not been setup for dealing with multiple locations yet')

        self.check_gas_spec_atm()
        self.check_wave_range_consistency()
        
        n_jobs = self.NCores if self.NCores is not None else 1
        
        SPECONV = np.zeros(self.Measurement.MEAS.shape) #Initalise the array where the spectra will be stored (NWAVE,NGEOM)
        for IGEOM in range(self.Measurement.NGEOM):

            #Calculating new wave array            
            self.Measurement.build_ils(IGEOM=IGEOM)
            wavecalc_min,wavecalc_max = self.Measurement.calc_wave_range(apply_doppler=True,IGEOM=IGEOM)
                
            #Reading tables in the required wavelength range
            self.SpectroscopyX = deepcopy(self.Spectroscopy)
            if self.SpectroscopyX.NGAS>0:
                self.SpectroscopyX.read_tables(wavemin=wavecalc_min,wavemax=wavecalc_max)
                self.SpectroscopyX.optimise_tables(self.Measurement,IGEOM=IGEOM,apply_doppler=True)

            #Call process_IAV to calculate FM at each emission ray
            results = Parallel(n_jobs=n_jobs)(
                delayed(copy.copy(self).process_IAV)(IAV,IGEOM,return_grad=False)
                for IAV in range(self.Measurement.NAV[IGEOM])
            )
            results_array = np.vstack(results)  #(NAV,NWAVE)
            
            #Applying weights to each emission ray
            for IAV in range(self.Measurement.NAV[IGEOM]):
                results_array[IAV,:] *= self.Measurement.WGEOM[IGEOM,IAV]

            SPEC = np.sum(results_array, axis=0)

            #Applying the Telluric transmission if its Spectroscopy exists
            if self.TelluricX is not None:
                if self.TelluricX.Spectroscopy is not None:
                    
                    #Looking for the calculation wavelengths
                    wavecalc_min_tel,wavecalc_max_tel = self.Measurement.calc_wave_range(apply_doppler=False,IGEOM=IGEOM)
                    self.TelluricX.Spectroscopy.read_tables(wavemin=wavecalc_min_tel,wavemax=wavecalc_max_tel)
                    
                    #Calculating the telluric transmission
                    WAVE_TELLURIC,TRANSMISSION_TELLURIC = self.TelluricX.calc_transmission()
                
                    #Interpolating the telluric transmission to the wavelengths of the planetary spectrum
                    wavecorr = self.MeasurementX.correct_doppler_shift(self.SpectroscopyX.WAVE)
                    TRANSMISSION_TELLURICx = np.interp(wavecorr,WAVE_TELLURIC,TRANSMISSION_TELLURIC)
                    
                    #Applying the telluric transmission to the planetary spectrum
                    SPEC *= TRANSMISSION_TELLURICx
                
            
            #Convolving the spectra with the Instrument line shape
            if self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.K_TABLES: #k-tables
                if os.path.exists(self.runname+'.fwh')==True:
                    FWHMEXIST=self.runname
                else:
                    FWHMEXIST=''

                SPECONV1 = self.Measurement.conv(self.SpectroscopyX.WAVE,SPEC,IGEOM=IGEOM,FWHMEXIST=FWHMEXIST)

            elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_TABLES: #LBL-tables
                SPECONV1 = self.Measurement.lblconv(self.SpectroscopyX.WAVE,SPEC,IGEOM=IGEOM)

            SPECONV[0:self.Measurement.NCONV[IGEOM],IGEOM] = SPECONV1[0:self.Measurement.NCONV[IGEOM]]
            
        #Applying any changes to the computed spectra required by the state vector
        dSPECONV = np.zeros((self.Measurement.NCONV.max(),self.Measurement.NGEOM,self.Variables.NX))
        SPECONV,dSPECONV = self.subspecret(SPECONV,dSPECONV)

        #Normalising measurement to a given wavelength if required
        for IGEOM in range(self.Measurement.NGEOM):
            if self.Measurement.IFORM == SpectraUnitEnum.Normalised_radiance:
                SPECONV[0:self.Measurement.NCONV[IGEOM],IGEOM] /= np.interp(self.Measurement.VNORM,self.Measurement.VCONV[0:self.Measurement.NCONV[IGEOM],IGEOM],SPECONV[0:self.Measurement.NCONV[IGEOM],IGEOM])


        return SPECONV

    ###############################################################################################

    def nemesisdiscfmg(
            self,
            include_tau_gas=True,
            include_tau_dust=True,
            include_tau_cia=True
    ):

        """
            FUNCTION NAME : nemesisdiscfmg()

            DESCRIPTION : This function computes a forward model but parallelises the averaging of emission arrays for disc averages.
                            This forward model type is especially useful for observations in which the planet is not spatially resolved.
                            Therefore, for computing a forward model, the radiative transfer calculations need to be performed for 
                            several emission angles (and limb points) and then averaged to produce a disc-averaged spectrum.
                            
                            This version is the same as nemesisdisc, but includes the computation of the gradients too

            INPUTS : none

            OPTIONAL INPUTS: none

            OUTPUTS :

                SPECMOD(NCONV,NGEOM) :: Modelled spectra

            CALLING SEQUENCE:

                ForwardModel.nemesisdiscfm()

            MODIFICATION HISTORY : Zach McQueen (30/09/2025)

        """
        
        from joblib import Parallel, delayed
        from copy import deepcopy
        
        #Errors and checks
        if self.Atmosphere.NLOCATIONS > 1:
            raise ValueError('error in nemesisdiscfmg :: archNEMESIS has not been setup for dealing with multiple locations yet')
            
        if self.Surface.NLOCATIONS > 1:
            raise ValueError('error in nemesisdiscfmg :: archNEMESIS has not been setup for dealing with multiple locations yet')

        self.check_gas_spec_atm()
        self.check_wave_range_consistency()
        
        n_jobs = self.NCores if self.NCores is not None else 1
        
        SPECONV = np.zeros(self.Measurement.MEAS.shape) #Initalise the array where the spectra will be stored (NWAVE,NGEOM)
        dSPECONV = np.zeros((self.Measurement.NCONV.max(),self.Measurement.NGEOM,self.Variables.NX))
        for IGEOM in range(self.Measurement.NGEOM):

            #Calculating new wave array            
            self.Measurement.build_ils(IGEOM=IGEOM)
            wavecalc_min,wavecalc_max = self.Measurement.calc_wave_range(apply_doppler=True,IGEOM=IGEOM)
                
            #Reading tables in the required wavelength range
            self.SpectroscopyX = deepcopy(self.Spectroscopy)
            if self.SpectroscopyX.NGAS>0:
                self.SpectroscopyX.read_tables(wavemin=wavecalc_min,wavemax=wavecalc_max)
                self.SpectroscopyX.optimise_tables(self.Measurement,IGEOM=IGEOM,apply_doppler=True)

            #Call process_IAV to calculate FM at each emission ray
            results = Parallel(n_jobs=n_jobs)(
                delayed(copy.copy(self).process_IAV)(IAV,IGEOM,return_grad=True)
                for IAV in range(self.Measurement.NAV[IGEOM])
            )
            
            # Unpack results into separate arrays
            results_FM, results_dFM = zip(*results)  # each is a tuple of arrays
            
            # Stack along the first dimension
            results_array = np.vstack(results_FM)       # shape (NAV, NWAVE)
            results_array_grad = np.stack(results_dFM, axis=0)  # shape (NAV, NWAVE, NX)
            
            #Applying weights to each emission ray
            for IAV in range(self.Measurement.NAV[IGEOM]):
                results_array[IAV,:] *= self.Measurement.WGEOM[IGEOM,IAV]
                results_array_grad[IAV,:,:] *= self.Measurement.WGEOM[IGEOM,IAV]

            SPEC = np.sum(results_array, axis=0)
            dSPEC = np.sum(results_array_grad, axis=0)
            
            #Applying the Telluric transmission if if its Spectroscopy exists
            if self.TelluricX is not None:
                if self.TelluricX.Spectroscopy is not None:
                    
                    #Looking for the calculation wavelengths
                    wavecalc_min_tel,wavecalc_max_tel = self.Measurement.calc_wave_range(apply_doppler=False,IGEOM=IGEOM)
                    self.TelluricX.Spectroscopy.read_tables(wavemin=wavecalc_min_tel,wavemax=wavecalc_max_tel)
                    
                    #Calculating the telluric transmission
                    WAVE_TELLURIC,TRANSMISSION_TELLURIC = self.TelluricX.calc_transmission()
                
                    #Interpolating the telluric transmission to the wavelengths of the planetary spectrum
                    wavecorr = self.MeasurementX.correct_doppler_shift(self.SpectroscopyX.WAVE)
                    TRANSMISSION_TELLURICx = np.interp(wavecorr,WAVE_TELLURIC,TRANSMISSION_TELLURIC)
                    
                    #Applying the telluric transmission to the planetary spectrum
                    SPEC *= TRANSMISSION_TELLURICx
                    dSPEC[:,:] = (dSPEC[:,:].T * TRANSMISSION_TELLURICx).T

            #Convolving the spectra with the Instrument line shape
            if self.Spectroscopy.ILBL == SpectralCalculationModeEnum.K_TABLES: #k-tables

                if os.path.exists(self.runname+'.fwh')==True:
                    FWHMEXIST=self.runname
                else:
                    FWHMEXIST=''

                SPECONV1,dSPECONV1 = self.Measurement.convg(self.SpectroscopyX.WAVE,SPEC,dSPEC,IGEOM=IGEOM,FWHMEXIST=FWHMEXIST)

            elif self.Spectroscopy.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_TABLES: #LBL-tables

                SPECONV1,dSPECONV1 = self.Measurement.lblconvg(self.SpectroscopyX.WAVE,SPEC,dSPEC,IGEOM=IGEOM)

            SPECONV[0:self.Measurement.NCONV[IGEOM],IGEOM] = SPECONV1[0:self.Measurement.NCONV[IGEOM]]
            dSPECONV[0:self.Measurement.NCONV[IGEOM],IGEOM,:] = dSPECONV1[0:self.Measurement.NCONV[IGEOM],:]

        #Applying any changes to the spectra required by the state vector
        SPECONV,dSPECONV = self.subspecret(SPECONV,dSPECONV)                

        return SPECONV,dSPECONV

    ###############################################################################################

    def nemesisPTfm(
            self,
            include_tau_gas=True,
            include_tau_dust=True,
            include_tau_cia=True,
            gradients=False
    ):

        """
            FUNCTION NAME : nemesisPTfm()

            DESCRIPTION : This function computes a forward model for a planetary transit observation

            INPUTS : none

            OPTIONAL INPUTS:

                gradients :: If True, the function will also compute the derivatives of the spectra with respect to the elements in the state vector

            OUTPUTS :

                SPECMOD(NCONV,NGEOM) :: Modelled spectra
                dSPECMOD(NCONV,NGEOM,NX) :: Derivatives of each spectrum with respect to the elements of the state vector (only if gradients=True)

            CALLING SEQUENCE:

                ForwardModel.nemesisPTfm()
                
            MODIFICATION HISTORY : Juan Alday (12/01/2025)

        """

        #from scipy import interpolate
        from copy import deepcopy

        #First we change the reference atmosphere taking into account the parameterisations in the state vector
        self.Variables1 = deepcopy(self.Variables)
        self.MeasurementX = deepcopy(self.Measurement)
        self.AtmosphereX = deepcopy(self.Atmosphere)
        self.ScatterX = deepcopy(self.Scatter)
        self.StellarX = deepcopy(self.Stellar)
        self.SurfaceX = deepcopy(self.Surface)
        self.LayerX = deepcopy(self.Layer)
        self.SpectroscopyX = deepcopy(self.Spectroscopy)
        self.CIAX = deepcopy(self.CIA)
        #flagh2p = False

        #Errors and checks
        self.check_gas_spec_atm()
        self.check_wave_range_consistency()
        if self.MeasurementX.IFORM != SpectraUnitEnum.TransitDepth:
            raise ValueError('error in nemesisPTfm :: Measurement unit must be set to TransitDepth (IFORM=2) for primary transit observations')
        if self.MeasurementX.NGEOM != 1:
            raise ValueError('error in nemesisPTfm :: Only one geometry is allowed for primary transit observations (NGEOM=1)')
        
        _lgr.info('Calculating forward model for primary transit observation')
    
        #Defining spectral range         
        self.Measurement.build_ils(IGEOM=0) 
        wavecalc_min,wavecalc_max = self.Measurement.calc_wave_range(apply_doppler=True,IGEOM=None)
            
        #Reading tables in the required wavelength range
        if self.SpectroscopyX.NGAS>0:
            self.SpectroscopyX.read_tables(wavemin=wavecalc_min,wavemax=wavecalc_max)
            self.SpectroscopyX.optimise_tables(self.Measurement,apply_doppler=True)

        #Setting up flag not to re-compute levels based on hydrostatic equilibrium (unless pressure or tangent altitude are retrieved)
        self.adjust_hydrostat = True

        #Mapping variables into different classes
        xmap = self.subprofretg() # xmap

        #Calculating the atmospheric paths
        self.LayerX.DUST_UNITS_FLAG = self.AtmosphereX.DUST_UNITS_FLAG
        self.calc_path_PT()
        BASEH_TANHE = np.zeros(self.PathX.NPATH)
        for i in range(self.PathX.NPATH):
            BASEH_TANHE[i] = self.LayerX.BASEH[self.PathX.LAYINC[int(self.PathX.NLAYIN[i]/2),i]]/1.0e3

        _lgr.debug('Tangent altitude of each spectrum')
        for i in range(self.PathX.NPATH):
            _lgr.debug('Path {:d} : Tangent altitude = {:.3f} km'.format(i,BASEH_TANHE[i]))

        #Calling CIRSrad to calculate the spectra
        if gradients is False:
            _lgr.info('Running CIRSrad for primary transit observation')
            SPECOUT = self.CIRSrad(
                include_tau_gas=include_tau_gas,
                include_tau_dust=include_tau_dust,
                include_tau_cia=include_tau_cia
            )  #Transmission spectra at the base of each layer
        else:
            _lgr.info('Running CIRSradg for primary transit observation')
            SPECOUT,dSPECOUT2,dTSURF = self.CIRSrad(
                include_tau_gas=include_tau_gas,
                include_tau_dust=include_tau_dust,
                include_tau_cia=include_tau_cia,
                return_grad=True
            )
      #Transmission spectra at the base of each layer

            #Mapping the gradients from Layer properties to Profile properties
            _lgr.info('Mapping gradients from Layer to Profile')
            dSPECOUT1 = self.map2pro_layers(dSPECOUT2, xmap)
            #(NWAVE,NVMR+2+NDUST,NPRO,NPATH)
            del dSPECOUT2

            #Mapping the gradients from Profile properties to elements in state vector
            _lgr.info('Mapping gradients from Profile to State Vector')
            dSPECOUT = map2xvec(dSPECOUT1,self.SpectroscopyX.NWAVE,self.AtmosphereX.NVMR,self.AtmosphereX.NDUST,self.AtmosphereX.NP,self.PathX.NPATH,self.Variables.NX,self.renormalise_dust_xmap(xmap))
            #(NWAVE,NPATH,NX)
            del dSPECOUT1

        #Calculating the area of the star
        area_star = np.pi * ( (self.StellarX.RADIUS*1.0e3)**2)   #Area of the star in m2
        
        #Calculating the area of the planet disk
        area_planet_disk = np.pi * ( (self.AtmosphereX.RADIUS + BASEH_TANHE[0]*1.0e3)**2)       #Area of the planet disk in m2

        #Calculating the absorption spectrum times the area of each annulus
        SPECMOD = np.zeros((self.SpectroscopyX.NWAVE,self.MeasurementX.NGEOM))
        dSPECMOD = np.zeros((self.SpectroscopyX.NWAVE,self.MeasurementX.NGEOM,self.Variables.NX))
        for i in range(self.PathX.NPATH-1):

            SPECTRUM0 = (1. - SPECOUT[:,i]) * 2. * np.pi * (BASEH_TANHE[i] * 1.0e3 + self.AtmosphereX.RADIUS)
            SPECTRUM1 = (1. - SPECOUT[:,i+1]) * 2. * np.pi * (BASEH_TANHE[i+1] * 1.0e3 + self.AtmosphereX.RADIUS)
            dH = (BASEH_TANHE[i+1] - BASEH_TANHE[i]) * 1.0e3
            SPECMOD[:,0] += 0.5 * (SPECTRUM0 + SPECTRUM1) * dH   #Integrating over height to get the total absorption area

            if gradients is True:

                dSPECTRUM0 = -dSPECOUT[:,i,:] * 2. * np.pi * (BASEH_TANHE[i] * 1.0e3 + self.AtmosphereX.RADIUS)
                dSPECTRUM1 = -dSPECOUT[:,i+1,:] * 2. * np.pi * (BASEH_TANHE[i+1] * 1.0e3 + self.AtmosphereX.RADIUS)
                dSPECMOD[:,0,:] += 0.5 * (dSPECTRUM0 + dSPECTRUM1) * dH   #Integrating over height to get the total absorption area

        #Calculating the transit depth spectrum
        SPECMOD = (SPECMOD + area_planet_disk) / area_star * 100.   #Transit depth spectrum 

        if gradients is True:
            dSPECMOD = dSPECMOD / area_star * 100.   #Gradients of the transit depth spectrum
        
        #Convolving the spectrum with the instrument line shape
        _lgr.info('Convolving spectra and gradients with instrument line shape')
        if gradients is False:

            if self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.K_TABLES:
                SPECONV = self.MeasurementX.conv(self.SpectroscopyX.WAVE,SPECMOD,IGEOM='All')
            elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_TABLES:
                SPECONV = self.MeasurementX.lblconv(self.SpectroscopyX.WAVE,SPECMOD,IGEOM='All')
            
            dSPECONV = np.zeros([self.MeasurementX.NCONV.max(),self.MeasurementX.NGEOM,self.Variables.NX])

            #Applying any changes to the spectra required by the state vector
            SPECONV,dSPECONV = self.subspecret(SPECONV,dSPECONV)

            return SPECONV

        else:

            if self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.K_TABLES:
                SPECONV,dSPECONV = self.MeasurementX.convg(self.SpectroscopyX.WAVE,SPECMOD,dSPECMOD,IGEOM='All')
            elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_TABLES:
                SPECONV,dSPECONV = self.MeasurementX.lblconvg(self.SpectroscopyX.WAVE,SPECMOD,dSPECMOD,IGEOM='All')

            #Applying any changes to the spectra required by the state vector
            SPECONV,dSPECONV = self.subspecret(SPECONV,dSPECONV)

            return SPECONV,dSPECONV
        
    ########################################################################

    def process_IAV(
            self,
            IAV,
            IGEOM,
            include_tau_gas=True,
            include_tau_dust=True,
            include_tau_cia=True,
            return_grad=False
    ):
        
        from copy import deepcopy

        #WGEOMTOT = 0.0
        #Selecting the relevant Measurement
        self.select_Measurement(IGEOM,IAV)

        #Making copy of classes to avoid overwriting them
        self.AtmosphereX = deepcopy(self.Atmosphere)
        self.ScatterX = deepcopy(self.Scatter)
        self.StellarX = deepcopy(self.Stellar)
        self.SurfaceX = deepcopy(self.Surface)
        self.LayerX = deepcopy(self.Layer)
        self.CIAX = deepcopy(self.CIA)
        self.TelluricX = deepcopy(self.Telluric)
        #flagh2p = False

        #Updating the required parameters based on the current geometry
        if self.MeasurementX.EMISS_ANG[0,0]>=0.0:
            self.ScatterX.SOL_ANG = self.MeasurementX.SOL_ANG[0,0]
            self.ScatterX.EMISS_ANG = self.MeasurementX.EMISS_ANG[0,0]
            self.ScatterX.AZI_ANG = self.MeasurementX.AZI_ANG[0,0]
        else:
            self.ScatterX.SOL_ANG = self.MeasurementX.TANHE[0,0]
            self.ScatterX.EMISS_ANG = self.MeasurementX.EMISS_ANG[0,0]

        #Changing the different classes taking into account the parameterisations in the state vector
        xmap = self.subprofretg()
        
        #Calling gsetpat to split the new reference atmosphere and calculate the path
        self.LayerX.DUST_UNITS_FLAG = self.AtmosphereX.DUST_UNITS_FLAG
        
        
        #Calling CIRSrad to perform the radiative transfer calculations
        if return_grad is True:
            
            #Setting up paths
            self.calc_pathg()
            
            #Calculating spectrum
            SPEC1X,dSPEC3X,dTSURFX = self.CIRSrad(
                include_tau_gas=include_tau_gas,
                include_tau_dust=include_tau_dust,
                include_tau_cia=include_tau_cia,
                return_grad=return_grad
            )
            
            _lgr.info("Mapping gradients from Profile to State Vector")
            
            dSPEC2X = self.map2pro_layers(dSPEC3X, xmap)
            del dSPEC3X

            #Mapping the gradients from Profile properties to elements in state vector
            _lgr.info('Mapping gradients from Profile to State Vector')
            dSPEC1X = map2xvec(dSPEC2X,self.SpectroscopyX.NWAVE,self.AtmosphereX.NVMR,self.AtmosphereX.NDUST,self.AtmosphereX.NP,self.PathX.NPATH,self.Variables.NX,self.renormalise_dust_xmap(xmap))
            #(NWAVE,NPATH,NX)
            del dSPEC2X

            #Adding the temperature surface gradient if required
            if self.Variables.JSURF>=0:
                dSPEC1X[:,0,self.Variables.JSURF] = dTSURFX[:,0]
                
            #Finalising output arrays
            if self.PathX.NPATH>1:  #If the calculation type requires several paths for a given geometry (e.g. netflux calculation)
                SPEC1 = np.zeros(self.PathX.NPATH*self.SpectroscopyX.NWAVE)  #We linearise all paths into 1 measurement
                dSPEC1 = np.zeros((self.PathX.NPATH*self.SpectroscopyX.NWAVE,self.Variables.NX))
                ip = 0
                for iPath in range(self.PathX.NPATH):
                    SPEC1[ip:ip+self.SpectroscopyX.NWAVE] = SPEC1X[:,iPath]
                    dSPEC1[ip:ip+self.SpectroscopyX.NWAVE,:] = SPEC1X[:,iPath,:]
                    ip += self.SpectroscopyX.NWAVE
            else:
                SPEC1 = SPEC1X[:,0]
                dSPEC1 = dSPEC1X[:,0,:]
                
            return SPEC1,dSPEC1

        else:
            
            #Setting up paths
            self.calc_path()
            
            #Calculating spectrum
            SPEC1X = self.CIRSrad(
                include_tau_gas=include_tau_gas,
                include_tau_dust=include_tau_dust,
                include_tau_cia=include_tau_cia,
                return_grad=return_grad
            )

            #Finalising output arrays
            if self.PathX.NPATH>1:  #If the calculation type requires several paths for a given geometry (e.g. netflux calculation)
                SPEC1 = np.zeros(self.PathX.NPATH*self.SpectroscopyX.NWAVE)  #We linearise all paths into 1 measurement
                ip = 0
                for iPath in range(self.PathX.NPATH):
                    SPEC1[ip:ip+self.SpectroscopyX.NWAVE] = SPEC1X[:,iPath]
                    ip += self.SpectroscopyX.NWAVE
            else:
                SPEC1 = SPEC1X[:,0]

            return SPEC1

    ###############################################################################################

    def chunked_execution(self, args):
        """
        This function takes chunks from the parallel execution in jacobian_nemesis and
        distributes jobs within the chunks to execute_fm.

        MODIFICATION HISTORY : Joe Penn (9/07/2024)
        """
        # Unpack args including both nemesisC and nemesisPT, plus n_jobs_internal
        start, end, xnx, ixrun, nemesisSO, nemesisL, nemesisC, nemesisdisc, nemesisPT, YNtot, nfm, n_jobs_internal = args
        
        results = np.copy(YNtot)  # Local copy to prevent conflicts
        for ifm in range(start, end):
            # Pass to execute_fm including all flags and internal core count
            inp = (ifm, nfm, xnx, ixrun, nemesisSO, nemesisL, nemesisC, nemesisdisc, nemesisPT, results, n_jobs_internal)
            results = self.execute_fm(inp)
        return start, results

    ###############################################################################################

    def execute_fm(
            self, 
            task_id : int, # task id
            sv_idx : int, # index of the variable in the state vector that is perturbed
            result_idx : int, # index that tells us where to put the result
            state_vector_perturbed : np.ndarray, # The perturbed state vector
            nemesisSO : bool = False,
            nemesisL : bool = False,
            nemesisdisc : bool = False,
            nemesisPT : bool = False,
            nemesisC : bool = False,
            log_level : None | int = None,
    ) -> tuple[int, int, np.ndarray]:
        _lgr.info(f'Forward model calculation task {task_id} started...')
        
        nemesis_method = self.select_nemesis_fm(
            nemesisSO=nemesisSO, 
            nemesisL=nemesisL, 
            nemesisdisc=nemesisdisc, 
            nemesisC=nemesisC, 
            nemesisPT=nemesisPT,
            analytical_gradient=False
        )
        
        # load state vector with state for this specific forward model
        self.Variables.XN[...] = state_vector_perturbed
        
        with logging.packagewide_level_cxt(log_level):
            SPECMOD = nemesis_method()
        
        
        return task_id, sv_idx, result_idx, SPECMOD
        
    
    ###############################################################################################

    def calculate_telluric_transmission(self):
        """
            FUNCTION NAME : nemesisfm()

            DESCRIPTION : This function computes a forward model

            INPUTS : none

            OPTIONAL INPUTS: none

            OUTPUTS :

                SPECMOD(NCONV,NGEOM) :: Modelled spectra

            CALLING SEQUENCE:

                ForwardModel.nemesisfm()

            MODIFICATION HISTORY : Juan Alday (14/03/2022)

        """


        SPECONV = np.zeros(self.Measurement.MEAS.shape) #Initalise the array where the spectra will be stored (NWAVE,NGEOM)
        for IGEOM in range(self.Measurement.NGEOM):

            #Calculating new wave array            
            self.Measurement.build_ils(IGEOM=IGEOM)
            wavecalc_min,wavecalc_max = self.Measurement.calc_wave_range(apply_doppler=True,IGEOM=IGEOM)

            #Reading tables in the required wavelength range
            self.SpectroscopyX = deepcopy(self.Spectroscopy)
            if self.SpectroscopyX.NGAS>0:
                self.SpectroscopyX.read_tables(wavemin=wavecalc_min,wavemax=wavecalc_max)
                self.SpectroscopyX.optimise_tables(self.Measurement,IGEOM=IGEOM,apply_doppler=True)

            #Changing the classes taken into account the parameters in the state vector
            _ = self.subprofretg()  #xmap

            #Applying the Telluric transmission if its Spectroscopy exists
            if self.TelluricX is not None:
                if self.TelluricX.Spectroscopy is not None:
                
                    #Looking for the calculation wavelengths
                    wavecalc_min_tel,wavecalc_max_tel = self.Measurement.calc_wave_range(apply_doppler=False,IGEOM=IGEOM)
                    self.TelluricX.Spectroscopy.read_tables(wavemin=wavecalc_min_tel,wavemax=wavecalc_max_tel)
                    
                    #Calculating the telluric transmission
                    WAVE_TELLURIC,TRANSMISSION_TELLURIC = self.TelluricX.calc_transmission()
                
                    #Interpolating the telluric transmission to the wavelengths of the planetary spectrum
                    wavecorr = self.MeasurementX.correct_doppler_shift(self.SpectroscopyX.WAVE)
                    TRANSMISSION_TELLURICx = np.interp(wavecorr,WAVE_TELLURIC,TRANSMISSION_TELLURIC)
                    
            
            #Convolving the spectra with the Instrument line shape or integrating over filter function
            if self.Measurement.IFORM == SpectraUnitEnum.Integrated_radiance:
                
                #Integrating the radiance over the filter function
                SPECONV[0:self.Measurement.NCONV[IGEOM],IGEOM] = self.Measurement.integrate_filter(self.SpectroscopyX.WAVE,TRANSMISSION_TELLURICx,IGEOM=IGEOM)
                
            else:
                
                #Convolving the spectra with the Instrument line shape
                if self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.K_TABLES: #k-tables
                    if os.path.exists(self.runname+'.fwh')==True:
                        FWHMEXIST=self.runname
                    else:
                        FWHMEXIST=''

                    SPECONV1 = self.Measurement.conv(self.SpectroscopyX.WAVE,TRANSMISSION_TELLURICx,IGEOM=IGEOM,FWHMEXIST=FWHMEXIST)

                elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_TABLES: #LBL-tables
                    SPECONV1 = self.Measurement.lblconv(self.SpectroscopyX.WAVE,TRANSMISSION_TELLURICx,IGEOM=IGEOM)

                elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_RUNTIME: #LBL-runtime calculations
                    SPECONV1 = self.Measurement.lblconv(self.SpectroscopyX.WAVE,TRANSMISSION_TELLURICx,IGEOM=IGEOM)

                SPECONV[0:self.Measurement.NCONV[IGEOM],IGEOM] = SPECONV1[0:self.Measurement.NCONV[IGEOM]]
                
        return SPECONV


    ###############################################################################################


    def jacobian_nemesis(self, NCores=1, nemesisSO=False, nemesisL=False, nemesisC=False, nemesisdisc=False, nemesisPT=False, analytical_gradient=True):

        """

            FUNCTION NAME : jacobian_nemesis()

            DESCRIPTION :

                This function calculates the measurement vector and the Jacobian matrix. With analytical_gradient=True,
                the derivatives available analytically are calculated with the forward model (nemesisfmg and the
                equivalents for the other observation types), and the rest of the state vector by finite differences,
                with the forward models calculated in parallel (NCores).

                The analytical derivatives include terms that NEMESIS (layerg, forwardnogX) leaves out, such as the
                change of the layer heights, pressures and amounts with temperature, so they can differ from those of
                NEMESIS; they agree with finite differences of the forward model.

                Fixed elements of the state vector (FIX=1) have zero columns in the Jacobian.

            INPUTS :

                Variables :: Python class defining the parameterisations and state vector
                Measurement :: Python class defining the measurements
                Atmosphere :: Python class defining the reference atmosphere
                Spectroscopy :: Python class defining the parameters required for the spectroscopic calculations
                Scatter :: Python class defining the parameters required for scattering calculations
                Stellar :: Python class defining the stellar spectrum
                Surface :: Python class defining the surface
                CIA :: Python class defining the Collision-Induced-Absorption cross-sections
                Layer :: Python class defining the layering scheme to be applied in the calculations

            OPTIONAL INPUTS:

                MakePlot :: If True, a summary plot is generated
                NCores :: Number of cores that can be used to parallelise the calculation of the jacobian matrix

            OUTPUTS :

                YN(NY) :: New measurement vector
                KK(NY,NX) :: Jacobian matrix

            CALLING SEQUENCE:

                YN,KK = jacobian_nemesis(Variables,Measurement,Atmosphere,Scatter,Stellar,Surface,CIA,Layer)

            MODIFICATION HISTORY : Joe Penn (9/07/2024)

        """

        #from copy import deepcopy

        #################################################################################
        # Making some calculations for storing all the arrays
        #################################################################################

        #Constructing state vector after perturbation of each of the elements and storing in matrix

        self.Variables.calc_DSTEP() #Calculating the step size for the perturbation of each element
        
        state_vector = np.array(self.Variables.XN) # copy
        state_vector_perturbations = np.tile(state_vector, (state_vector.size,1)) + np.diag(self.Variables.DSTEP)


        #################################################################################
        # Calculating the first forward model and the analytical part of Jacobian
        #################################################################################

        #Forward model used for the analytical part of the Jacobian
        nemesis_grad_method = self.select_nemesis_fm(
            nemesisSO=nemesisSO,
            nemesisL=nemesisL,
            nemesisC=nemesisC,
            nemesisdisc=nemesisdisc,
            nemesisPT=nemesisPT,
            analytical_gradient=True
        )
        #Multiple scattering gradients (adjoint) and aerosol optical property gradients are only included in nemesisfmg
        full_gradients = nemesis_grad_method.func == self.nemesisfmg

        #self.Variables.NUM[:] = 1     #Uncomment for trying numerical differentiation
        if (
            analytical_gradient is False                                             # If analytical gradients are turned off, gradients are all calculated numerically
            or ((self.Scatter.ISCAT == ScatteringCalculationModeEnum.MULTIPLE_SCATTERING) and (not full_gradients)) # Multiple scattering gradients only with nemesisfmg
            or ((self.Scatter.ISCAT != ScatteringCalculationModeEnum.MULTIPLE_SCATTERING) and (self.Scatter.ISCAT != ScatteringCalculationModeEnum.THERMAL_EMISSION))  #Other scattering calculations: gradients calculated numerically
            or (self.Layer.LAYTYP == LayerTypeEnum.EQUAL_PATH_LENGTH) #The layer derivatives do not include the change of the heights for LAYTYP=3
        ):
            sv_numerical_grads = np.ones((state_vector.size,), dtype=bool)
        else:
            sv_numerical_grads = self.Variables.NUM == 1
        
        #Models that only change the optical properties of the aerosols have analytical gradients if they calculate
        #their derivatives and the forward model includes them; the others are calculated numerically
        ix = 0
        for model in self.Variables.models:
            nx = model.n_state_vector_entries
            if model.optical_properties_only and not (full_gradients and model.optical_gradients_available):
                sv_numerical_grads[ix:ix+nx] = True
            ix += nx
        
        numerical_grad_idxs = np.flatnonzero(sv_numerical_grads & (self.Variables.FIX==0))
        analytical_grad_idxs = np.flatnonzero(~sv_numerical_grads & (self.Variables.FIX==0))
        
        state_vector_calc_complete = False
        YN = np.zeros((self.Measurement.NY,), dtype=float) # state vector result
        KK = np.zeros([self.Measurement.NY,self.Variables.NX]) # jacobian
        
        # If we have analytical gradients to calculate, do so here
        if analytical_grad_idxs.size >= 1:
            _lgr.info('Calculating analytical part of the Jacobian :: Calling nemesisfmg ')
            #The analytical part is a single forward model with gradients: the multiple scattering calculation
            #(the most expensive part) uses NCores threads
            self.scattering_threads = NCores if NCores is not None else 1
            try:
                SPECMOD,dSPECMOD = nemesis_grad_method()
            finally:
                self.scattering_threads = 1
        
            self.Measurement.pack_array_by_geom(SPECMOD, out=YN)
            KK[:,analytical_grad_idxs] = self.Measurement.pack_array_by_geom(dSPECMOD)[:, analytical_grad_idxs]
            state_vector_calc_complete = True
        
        
        # If we have numerical gradients to calculate, do so here
        if numerical_grad_idxs.size >= 1:
        
            YN_pertrubations = np.zeros((self.Measurement.NY, numerical_grad_idxs.size), dtype=float)
        
            # If we have not yet got the state vector calculation, add it to the gradients to the list of calculations
            n_calcs = numerical_grad_idxs.size + (0 if state_vector_calc_complete else 1)
            n_cores = NCores if NCores is not None else 1
            job_pool_size = min(n_calcs, n_cores)
            _lgr.info(f'{n_calcs=} {n_cores=} {job_pool_size=}')
            
            job_arg_list = []
            static_kwargs = dict(
                nemesisSO=nemesisSO, 
                nemesisL=nemesisL, 
                nemesisdisc=nemesisdisc, 
                nemesisPT=nemesisPT, 
                nemesisC=nemesisC,
                log_level=logging.ERROR if job_pool_size > 1 else None
            )
            if not state_vector_calc_complete:
                job_arg_list.append(
                    (-1, -1, state_vector, static_kwargs)
                )
            
            for result_idx, sv_idx in enumerate(numerical_grad_idxs):
                job_arg_list.append(
                    (sv_idx, result_idx, state_vector_perturbations[sv_idx], static_kwargs)
                )
            
            n_tasks = len(job_arg_list)
            _lgr.info(f'{n_tasks=}')
            
            # NOTE: This may not properly isolate `self.Variables` between multiple iterations,
            #       there could be a race condition when setting `self.Variables.XN` for each task.
            job_results = Parallel(
                n_jobs=job_pool_size,
                return_as = 'generator_unordered',
            )(
                delayed(self.execute_fm)(task_id, sv_idx, result_idx, sv, **kwargs) for task_id, (sv_idx, result_idx, sv, kwargs) in enumerate(job_arg_list)
            )
            
            for i, (task_id, sv_idx, result_idx, SPECMOD) in enumerate(job_results):
                _lgr.info(f'Forward model calculation task {task_id} finished [{i+1}/{n_tasks}]')
                #assert np.all(self.Variables.XN == state_vector), "Jacobian calculation must not alter the state vector"
                
                if sv_idx == -1:
                    self.Measurement.pack_array_by_geom(SPECMOD, out=YN)
                else:
                    self.Measurement.pack_array_by_geom(SPECMOD, out=YN_pertrubations[:,result_idx])
            
            self.Variables.XN[...] == state_vector # Ensure state vector is reset
            
            _lgr.info(f'{KK.shape=} {YN_pertrubations.shape=} {YN.shape=} {self.Variables.DSTEP.shape=}')
            KK[:,numerical_grad_idxs] = (YN_pertrubations - YN[:,None]) / self.Variables.DSTEP[None,numerical_grad_idxs]
        
        
        
        
        
        return YN, KK



    ###############################################################################################
    ###############################################################################################
    # MAPPING THE STATE VECTOR (MODEL PARAMETERISATIONS) INTO THE REFERENCE CLASSES
    ###############################################################################################
    ###############################################################################################


    ###############################################################################################

    def _get_ipar(self, varident : np.ndarray[[3],int]) -> None | int:
        """
        Calculates the value of 'ipar', an integer that encodes which
        atmospheric profile is to be retrieved. Returns 'None' if the
        parameterised model is not an atmospheric one.
        """
        if (
            (varident[2] < 100 or 1000 <= varident[2] <= 1100)
            and (varident[2] != 103)
                ):
            if varident[0]==0:     #Temperature is to be retrieved
                ipar = self.AtmosphereX.NVMR
            elif varident[0]>0:    #Gas VMR is to be retrieved
                jvmr = np.nonzero( (np.array(self.AtmosphereX.ID)==varident[0]) & (np.array(self.AtmosphereX.ISO)==varident[1]) )[0]
                assert len(jvmr)==1, 'Cannot have more than one gas VMR retrieved at once'
                ipar = int(jvmr[0])
            elif varident[0]<0: # aerosol species density is to be retrieved
                jcont = -int(varident[0])
                ipar = self.AtmosphereX.NVMR + jcont
            return ipar

        elif(
            (varident[2]==103)   #Telluric atmosphere
                ):

            if varident[0]==0:     #Temperature is to be retrieved
                ipar = self.TelluricX.Atmosphere.NVMR
            elif varident[0]>0:    #Gas VMR is to be retrieved
                jvmr = np.nonzero( (np.array(self.TelluricX.Atmosphere.ID)==varident[0]) & (np.array(self.TelluricX.Atmosphere.ISO)==varident[1]) )[0]
                assert len(jvmr)==1, 'Cannot have more than one gas VMR retrieved at once'
                ipar = int(jvmr[0])
            elif varident[0]<0: # aerosol species density is to be retrieved
                jcont = -int(varident[0])
                ipar = self.TelluricX.Atmosphere.NVMR + jcont
            return ipar

        else:
            return None

    ###############################################################################################
 
    def subprofretg(self):

        """
            FUNCTION NAME : subprogretg()

            DESCRIPTION : Updates the reference classes based on the variables and parameterisations in the
                        state vector. Changes to other parameters in the model based on the variables
                        and parameterisations in the state vector are also performed here. However,
                        the functional derivatives to these other parameters are not included since
                        they cannot be determined analytically.

            INPUTS : none

            OPTIONAL INPUTS: none

            OUTPUTS :

                xmap(maxv,ngas+2+ncont,npro) :: Matrix relating functional derivatives calculated
                                                by CIRSRADG to the elements of the state vector.
                                                Elements of XMAP are the rate of change of
                                                the profile vectors (i.e. temperature, vmr prf
                                                files) with respect to the change in the state
                                                vector elements. So if X1(J) is the modified
                                                temperature,vmr,clouds at level J to be
                                                written out to runname.prf or aerosol.prf then
                                                XMAP(K,L,J) is d(X1(J))/d(XN(K)) and where
                                                L is the identifier (1 to NGAS+1+2*NCONT)

            CALLING SEQUENCE:

                xmap = ForwardModel.subprofretg()

            MODIFICATION HISTORY : Juan Alday (15/03/2022)

        """

        #Make sure the reference vmrs add up to 1 before applying the models, scaling all gases
        #(as subprofretg.f does after reading the reference profile)
        if self.AtmosphereX.AMFORM == AtmosphericProfileFormatEnum.CALC_MOLECULAR_WEIGHT_SCALE_VMR_TO_ONE:
            self.AtmosphereX.adjust_VMR(ISCALE=np.ones(self.AtmosphereX.NVMR,dtype='int32'),apply_svp=False)
            self.AtmosphereX.calc_molwt()

        #Checking if hydrostatic equilibrium needs to be used for any parameterisation
        if self.Variables.JPRE!=-1:
            self.adjust_hydrostat = True
        if self.Variables.JTAN!=-1:
            self.adjust_hydrostat = True
            
        #Modify profile via hydrostatic equation to make sure the atm is in hydrostatic equilibrium
        if self.adjust_hydrostat==True:
            if self.Variables.JPRE==-1:
                jhydro = 0
                #Then we modify the altitude levels and keep the pressures fixed
                self.AtmosphereX.adjust_hydrostatH()
                self.AtmosphereX.calc_grav()   #Updating the gravity values at the new heights
            else:
                
                #Then we modifify the pressure levels and keep the altitudes fixed
                jhydro = 1
                ix = 0
                for ivar in range(self.Variables.NVAR):
                    #Get the index of the parameterisation
                    ipar = self._get_ipar(self.Variables.VARIDENT[ivar])
                    if self.Variables.VARIDENT[ivar,2]==666:
                        # Re-compute pressure levels based pressure at tangent height on hydrostatic equilibrum
                        self.Variables.models[ivar].calculate_from_subprofretg(self, ix, ipar, ivar, 0.0)
                    ix += self.Variables.models[ivar].n_state_vector_entries

        #Calculate atmospheric density
        _ = self.AtmosphereX.calc_rho() #rho kg/m3


        # NOTE: instead of having two different versions of `xmap`, just use the multiple location version.
        #Initialising xmap
        if self.AtmosphereX.NLOCATIONS==1:
            # `xmap` is functional derivatives of state vector w.r.t profiles for each location
            # let:
            #   k = index of state_vector
            #   l = index of profile
            #   j = index of point in the l^th profile (all profiles are on the same height/pressure grid
            #   i = index of the location
            # then
            #   xmap[k,l,j,i] = d[profile_j]/d[state_vector_k] for the l^th profile at the i^th location
            
            # `xmap` shape is defined as follows:
            # shape = (
            #   number of values in the state vector, 
            #   number of volume mixing ratios in atmosphere 
            #       + number of aerosol profiles in atmosphere
            #       + 1 for para h2 fraction profile in atmosphere
            #       + 1 for fractional cloud cover profile in atmosphere,
            #   number of points in atmosphere profiles (i.e. number of height levels, at which pressure, temperature, etc. is defined),
            #   number of locations
            # )
            xmap = np.zeros((self.Variables.NX,self.AtmosphereX.NVMR+2+self.AtmosphereX.NDUST,self.AtmosphereX.NP))
        else:
            #raise ValueError('error in subprofretg :: subprofretg has not been upgraded yet to deal with multiple locations')
            xmap = np.zeros((self.Variables.NX,self.AtmosphereX.NVMR+2+self.AtmosphereX.NDUST,self.AtmosphereX.NP,self.AtmosphereX.NLOCATIONS))

        #Going through the different variables an updating the atmosphere accordingly
        ix = 0
        for ivar in range(self.Variables.NVAR):
            
            
            ipar = self._get_ipar(self.Variables.VARIDENT[ivar])


            #Model parameterisation applies to atmospheric parameters in multiple locations
            if ((self.Variables.VARIDENT[ivar,2]>=1000) 
                    and (self.Variables.VARIDENT[ivar,2]<=1100)
                    and (self.AtmosphereX.NLOCATION <= 1)
                ):
                    raise ValueError('error in subprofretg :: Models 1000-1100 are meant to be used for models of atmospheric properties in multiple locations')


            # Calculate state vector for the model
            self.Variables.models[ivar].calculate_from_subprofretg(self, ix, ipar, ivar, xmap)
            ix += self.Variables.models[ivar].n_state_vector_entries


        #Now check if any gas in the retrieval saturates

        if self.AtmosphereX.AMFORM == AtmosphericProfileFormatEnum.CALC_MOLECULAR_WEIGHT_SCALE_VMR_TO_ONE:
            #Find the gases whose vmr is retrieved so that we do not adjust them
            ISCALE = np.ones(self.AtmosphereX.NVMR,dtype='int32')
            for ivar in range(self.Variables.NVAR):
                if self.Variables.VARIDENT[ivar,0]>0:
                    #Then it is gas parameterisation
                    igas = np.where( (self.AtmosphereX.ID==self.Variables.VARIDENT[ivar,0]) & (self.AtmosphereX.ISO==self.Variables.VARIDENT[ivar,1]) )[0]
                    if len(igas)==1:
                        ISCALE[igas] = 0
                    elif len(igas)>1:
                        raise ValueError('error :: There are several parameterisations affecting the same gas')
                        
            self.AtmosphereX.adjust_VMR(ISCALE=ISCALE)
            self.AtmosphereX.calc_molwt()

            #The gases that are not retrieved are scaled so that the vmrs add up to 1 at each level:
            #q_j = q_j,ref (1-S1)/(sum of q_k,ref not retrieved), with S1 the sum of the retrieved vmrs, so that
            #dq_j/dx = -q_j dS1/dx / (1-S1)
            if (xmap is not None) and np.any(ISCALE==0) and np.any(ISCALE==1):
                if xmap.ndim==3:
                    VMR = self.AtmosphereX.VMR
                    S1 = VMR[:,ISCALE==0].sum(axis=1)                                    #(NP)
                    dS1dx = xmap[:,np.where(ISCALE==0)[0],:].sum(axis=1)                 #(NX,NP)
                    for j in np.where(ISCALE==1)[0]:
                        xmap[:,j,:] = xmap[:,j,:] - dS1dx * (VMR[:,j] / (1.0-S1))[None,:]
                else:
                    self.warn_once('vmr_scaling_locations',
                                   'subprofretg :: scaling of the vmrs to add up to 1 not accounted for in the gradients with multiple locations')

        
        
        #Re-scale H/P based on the hydrostatic equilibrium equation
        if self.adjust_hydrostat==True:
            if jhydro==0:
                #Then we modify the altitude levels and keep the pressures fixed
                self.AtmosphereX.adjust_hydrostatH()
                self.AtmosphereX.calc_grav()   #Updating the gravity values at the new heights
            else:
                
                #Modifying pressure levels based on the hydrostatic equilibrium equation
                ix = 0
                for ivar in range(self.Variables.NVAR):
                    #Get the index of the parameterisation
                    ipar = self._get_ipar(self.Variables.VARIDENT[ivar])
                    if self.Variables.VARIDENT[ivar,2]==666:
                        # Re-compute pressure levels based pressure at tangent height on hydrostatic equilibrum
                        self.Variables.models[ivar].calculate_from_subprofretg(self, ix, ipar, ivar, 0.0)
                    ix += self.Variables.models[ivar].n_state_vector_entries

        #Patch for model -1, since the aerosol density is defined in particles per gram of atm (depends on the density)
        #Going through the different variables an updating the atmosphere accordingly
        ix = 0
        for ivar in range(self.Variables.NVAR):

            ipar = self._get_ipar(self.Variables.VARIDENT[ivar])

            #Model parameterisation applies to atmospheric parameters in multiple locations
            if ((self.Variables.VARIDENT[ivar,2]>=1000) 
                    and (self.Variables.VARIDENT[ivar,2]<=1100)
                    and (self.AtmosphereX.NLOCATION <= 1)
                ):
                    raise ValueError('error in subprofretg :: Models 1000-1100 are meant to be used for models of atmospheric properties in multiple locations')

            # Patch state vector for the model
            self.Variables.models[ivar].patch_from_subprofretg(self, ix, ipar, ivar, xmap)
            ix += self.Variables.models[ivar].n_state_vector_entries
        
        return xmap

    ###############################################################################################

    def subspecret(self,SPECMOD,dSPECMOD):

        """
        FUNCTION NAME : subspecret()

        DESCRIPTION : Performs any required changes to the modelled spectra based on the parameterisations
                      included in the state vector. These changes can include for example the superposition
                      of diffraction orders in an AOTF spectrometer or the scaling of the spectra to account
                      for hemispheric assymmetries in exoplanet retrievals.

        INPUTS :

            Measurement :: Python class defining the observation
            Variables :: Python class defining the parameterisations and state vector
            SPECMOD(NCONV,NGEOM) :: Modelled spectrum in each geometry (convolved with ILS)
            dSPECMOD(NCONV,NGEOM,NX) :: Modelled gradients in each geometry (convolved with ILS)

        OPTIONAL INPUTS: None
        
        OUTPUTS :

            SPECMOD :: Updated modelled spectrum
            dSPECMOD :: Updated gradients

        CALLING SEQUENCE:

            SPECMOD,dSPECMOD = subspecret(SPECMOD,dSPECMOD)

        MODIFICATION HISTORY : Juan Alday (15/03/2021)

        """

        #Going through the different variables an updating the spectra and gradients accordingly
        ix = 0
        for ivar in range(self.Variables.NVAR):
            _lgr.debug(f'subspecret :: Updating spectra and gradients for variable {ivar+1} of {self.Variables.NVAR}')
            _lgr.debug(f'subspecret :: Variable identifier: {self.Variables.VARIDENT[ivar,:]}')
            _lgr.debug(f'subspecret :: ix = {ix}, n_state_vector_entries = {self.Variables.models[ivar].n_state_vector_entries}')
            self.Variables.models[ivar].calculate_from_subspecret(self, ix, ivar, SPECMOD, dSPECMOD)
            ix += self.Variables.models[ivar].n_state_vector_entries

        return SPECMOD,dSPECMOD

    ###############################################################################################

    def subspeconv(self,WAVE,SPECMOD,dSPECONV):

        """
        FUNCTION NAME : subspeconv()

        DESCRIPTION : Calculate the gradients for any model parameterisation that involves the convolution
                       of the modelled spectrum with the instrument lineshape. These parameterisations can 
                       include for example the retrieval of the spectral resolution of the instrument function,
                       in case it is not well characterised. 

        INPUTS :

            Measurement :: Python class defining the observation
            Variables :: Python class defining the parameterisations and state vector
            WAVE(NWAVE) :: Calculation wavelengths or wavenumbers
            SPECMOD(NWAVE,NGEOM) :: Modelled spectrum in each geometry (not yet convolved with ILS)
            dSPECONV(NCONV,NGEOM,NX) :: Modelled gradients in each geometry (previously convolved with ILS)

        OPTIONAL INPUTS: none

        OUTPUTS :

            dSPECONV :: Updated gradients in each geometry

        CALLING SEQUENCE:

            SPECONV = subspecret(Measurement,Variables,SPECMOD,dSPECONV)

        MODIFICATION HISTORY : Juan Alday (15/07/2022)

        """

        model229 = NotImplemented
        model230 = NotImplemented
        #Going through the different variables an updating the spectra and gradients accordingly
        ix = 0
        for ivar in range(self.Variables.NVAR):

            if self.Variables.VARIDENT[ivar,0]==229:
                #Model 229. Retrieval of instrument line shape for ACS-MIR (v2)
                #***************************************************************

                #Getting the reference values for the ILS parameterisation
                par1 = self.Variables.XN[ix]
                par2 = self.Variables.XN[ix+1]
                par3 = self.Variables.XN[ix+2]
                par4 = self.Variables.XN[ix+3]
                par5 = self.Variables.XN[ix+4]
                par6 = self.Variables.XN[ix+5]
                par7 = self.Variables.XN[ix+6]

                self.MeasurementX = model229(self.MeasurementX,par1,par2,par3,par4,par5,par6,par7)

                #Performing first convolution of the spectra
                SPECONV_ref = self.MeasurementX.lblconv(WAVE,SPECMOD,IGEOM='All')

                #Going through each of the parameters to calculate the gradients

                par11 = self.Variables.XN[ix]*1.05
                self.MeasurementX = model229(self.MeasurementX,par11,par2,par3,par4,par5,par6,par7)
                SPECONV1 = self.MeasurementX.lblconv(WAVE,SPECMOD,IGEOM='All')
                dSPECONV[:,:,ix] = (SPECONV1-SPECONV_ref)/(par11-par1)

                par21 = self.Variables.XN[ix+1]*1.05
                self.MeasurementX = model229(self.MeasurementX,par1,par21,par3,par4,par5,par6,par7)
                SPECONV1 = self.MeasurementX.lblconv(WAVE,SPECMOD,IGEOM='All')
                dSPECONV[:,:,ix+1] = (SPECONV1-SPECONV_ref)/(par21-par2)

                par31 = self.Variables.XN[ix+2]*1.05
                self.MeasurementX = model229(self.MeasurementX,par1,par2,par31,par4,par5,par6,par7)
                SPECONV1 = self.MeasurementX.lblconv(WAVE,SPECMOD,IGEOM='All')
                dSPECONV[:,:,ix+2] = (SPECONV1-SPECONV_ref)/(par31-par3)

                par41 = self.Variables.XN[ix+3]*1.05
                self.MeasurementX = model229(self.MeasurementX,par1,par2,par3,par41,par5,par6,par7)
                SPECONV1 = self.MeasurementX.lblconv(WAVE,SPECMOD,IGEOM='All')
                dSPECONV[:,:,ix+3] = (SPECONV1-SPECONV_ref)/(par41-par4)

                par51 = self.Variables.XN[ix+4]*1.05
                self.MeasurementX = model229(self.MeasurementX,par1,par2,par3,par4,par51,par6,par7)
                SPECONV1 = self.MeasurementX.lblconv(WAVE,SPECMOD,IGEOM='All')
                dSPECONV[:,:,ix+4] = (SPECONV1-SPECONV_ref)/(par51-par5)

                par61 = self.Variables.XN[ix+5]*1.05
                self.MeasurementX = model229(self.MeasurementX,par1,par2,par3,par4,par5,par61,par7)
                SPECONV1 = self.MeasurementX.lblconv(WAVE,SPECMOD,IGEOM='All')
                dSPECONV[:,:,ix+5] = (SPECONV1-SPECONV_ref)/(par61-par6)

                par71 = self.Variables.XN[ix+6]*1.05
                self.MeasurementX = model229(self.MeasurementX,par1,par2,par3,par4,par5,par6,par71)
                SPECONV1 = self.MeasurementX.lblconv(WAVE,SPECMOD,IGEOM='All')
                dSPECONV[:,:,ix+6] = (SPECONV1-SPECONV_ref)/(par71-par7)

                #ipar = -1
                ix = ix + self.Variables.NXVAR[ivar]

            elif self.Variables.VARIDENT[ivar,0]==230:
                #Model 230. Retrieval of multiple instrument line shapes for ACS-MIR (multiple spectral windows)
                #***************************************************************

                #Getting reference values and calculating the reference convolved spectrum
                nwindows = int(self.Variables.VARPARAM[ivar,0])
                liml = np.zeros(nwindows)
                limh = np.zeros(nwindows)
                i0 = 1
                for iwin in range(nwindows):
                    liml[iwin] = self.Variables.VARPARAM[ivar,i0]
                    limh[iwin] = self.Variables.VARPARAM[ivar,i0+1]
                    i0 = i0 + 2

                par1 = np.zeros((7,nwindows))
                il = 0
                for iwin in range(nwindows):
                    for jwin in range(7):
                        par1[jwin,iwin] = self.Variables.XN[ix+il]
                        il = il + 1

                self.MeasurementX = model230(self.MeasurementX,nwindows,liml,limh,par1)

                #Performing first convolution of the spectra
                SPECONV_ref = self.MeasurementX.lblconv(WAVE,SPECMOD,IGEOM='All')

                il = 0
                for iwin in range(nwindows):
                    for jwin in range(7):
                        par2 = np.zeros(par1.shape)
                        par2[:,:] = par1[:,:]
                        par2[jwin,iwin] = par1[jwin,iwin] * 1.05

                        self.MeasurementX = model230(self.MeasurementX,nwindows,liml,limh,par2)

                        SPECONV1 = self.MeasurementX.lblconv(WAVE,SPECMOD,IGEOM='All')
                        dSPECONV[:,:,ix+il] = (SPECONV1-SPECONV_ref)/(par2[jwin,iwin]-par1[jwin,iwin])

                        il = il + 1

                ix = ix + self.Variables.NXVAR[ivar]

            else:
                ix = ix + self.Variables.NXVAR[ivar]

        return dSPECONV

    ###############################################################################################
    ###############################################################################################
    # PATH CALCULATION AND DEFINITION OF GEOMETRY
    ###############################################################################################
    ###############################################################################################


    ###############################################################################################

    def select_Measurement(self,IGEOM,IAV):

        """
            FUNCTION NAME : select_Measurement()

            DESCRIPTION : This function fills the MeasurementX class with the information about
                          a specific measurement that wants to be modelled

            INPUTS :

                IGEOM :: Integer defining the number of the geometry (from 0 to NGEOM - 1)
                IAV :: Integer defining the number of the averaging point for the geometry (from 0 to NAV(IGEOM))

            OPTIONAL INPUTS: none

            OUTPUTS :

                Updated Measurement1 class

            CALLING SEQUENCE:

                ForwardModel.select_Measurement(IGEOM,IAV)

            MODIFICATION HISTORY : Juan Alday (25/08/2022)

        """

        self.MeasurementX.IPZEN = self.Measurement.IPZEN
        self.MeasurementX.NGEOM = 1
        self.MeasurementX.FWHM = self.Measurement.FWHM
        self.MeasurementX.IFORM = SpectraUnitEnum(self.Measurement.IFORM)
        self.MeasurementX.ISPACE = WaveUnitEnum(self.Measurement.ISPACE)

        #Selecting the measurement and spectral points
        NCONV = np.zeros(self.MeasurementX.NGEOM,dtype='int32')
        VCONV = np.zeros((self.Measurement.NCONV[IGEOM],self.MeasurementX.NGEOM))
        MEAS = np.zeros((self.Measurement.NCONV[IGEOM],self.MeasurementX.NGEOM))
        ERRMEAS = np.zeros((self.Measurement.NCONV[IGEOM],self.MeasurementX.NGEOM))
        
        NCONV[0] = self.Measurement.NCONV[IGEOM]
        self.MeasurementX.NCONV = NCONV

        VCONV[:,0] = self.Measurement.VCONV[0:NCONV[0],IGEOM]
        self.MeasurementX.edit_VCONV(VCONV)
        
        MEAS[:,0] = self.Measurement.MEAS[0:NCONV[0],IGEOM]
        self.MeasurementX.edit_MEAS(MEAS)
        
        ERRMEAS[:,0] = self.Measurement.ERRMEAS[0:NCONV[0],IGEOM]
        self.MeasurementX.edit_ERRMEAS(ERRMEAS)
        
        #Selecting the geometry
        if self.Measurement.EMISS_ANG[IGEOM,IAV]>=0:
            NAV = np.ones(self.MeasurementX.NGEOM,dtype='int32')
            FLAT = np.zeros((self.MeasurementX.NGEOM,NAV[0]))
            FLON = np.zeros((self.MeasurementX.NGEOM,NAV[0]))
            WGEOM = np.zeros((self.MeasurementX.NGEOM,NAV[0]))
            SOL_ANG = np.zeros((self.MeasurementX.NGEOM,NAV[0]))
            EMISS_ANG = np.zeros((self.MeasurementX.NGEOM,NAV[0]))
            AZI_ANG = np.zeros((self.MeasurementX.NGEOM,NAV[0]))
            
            FLAT[0,0] = self.Measurement.FLAT[IGEOM,IAV]
            FLON[0,0] = self.Measurement.FLON[IGEOM,IAV]
            WGEOM[0,0] = self.Measurement.WGEOM[IGEOM,IAV]
            AZI_ANG[0,0] = self.Measurement.AZI_ANG[IGEOM,IAV]
            SOL_ANG[0,0] = self.Measurement.SOL_ANG[IGEOM,IAV]
            EMISS_ANG[0,0] = self.Measurement.EMISS_ANG[IGEOM,IAV]
            
            self.MeasurementX.NAV = NAV
            self.MeasurementX.edit_FLAT(FLAT)
            self.MeasurementX.edit_FLON(FLON)
            self.MeasurementX.edit_WGEOM(WGEOM)
            self.MeasurementX.edit_AZI_ANG(AZI_ANG)
            self.MeasurementX.edit_SOL_ANG(SOL_ANG)
            self.MeasurementX.edit_EMISS_ANG(EMISS_ANG)
        else:
            NAV = np.ones(self.MeasurementX.NGEOM,dtype='int32')
            FLAT = np.zeros((self.MeasurementX.NGEOM,NAV[0]))
            FLON = np.zeros((self.MeasurementX.NGEOM,NAV[0]))
            WGEOM = np.zeros((self.MeasurementX.NGEOM,NAV[0]))
            TANHE = np.zeros((self.MeasurementX.NGEOM,NAV[0]))
            EMISS_ANG = np.zeros((self.MeasurementX.NGEOM,NAV[0]))
            AZI_ANG = np.zeros((self.MeasurementX.NGEOM,NAV[0]))
            
            FLAT[0,0] = self.Measurement.FLAT[IGEOM,IAV]
            FLON[0,0] = self.Measurement.FLON[IGEOM,IAV]
            WGEOM[0,0] = self.Measurement.WGEOM[IGEOM,IAV]
            TANHE[0,0] = self.Measurement.TANHE[IGEOM,IAV]
            EMISS_ANG[0,0] = self.Measurement.EMISS_ANG[IGEOM,IAV]
            
            self.MeasurementX.NAV = NAV
            self.MeasurementX.edit_FLAT(FLAT)
            self.MeasurementX.edit_FLON(FLON)
            self.MeasurementX.edit_WGEOM(WGEOM)
            self.MeasurementX.edit_TANHE(TANHE)
            self.MeasurementX.edit_EMISS_ANG(EMISS_ANG)

        self.MeasurementX.LATITUDE = self.MeasurementX.FLAT[0,0]
        self.MeasurementX.LONGITUDE = self.MeasurementX.FLON[0,0]

    ###############################################################################################

    def select_location(self,ILOC):

        """
            FUNCTION NAME : select_location()

            DESCRIPTION : This function fills the AtmosphereX and SurfaceX classes with the information
                          about the specific location where the forward model wants to be performed

            INPUTS :

                ILOC :: Integer defining the number of the location (from 0 to NLOCATION - 1)

            OPTIONAL INPUTS: none

            OUTPUTS :

                Updated MeasurementX and SurfaceX classes
            CALLING SEQUENCE:

                ForwardModel.select_location(ILOC)

            MODIFICATION HISTORY : Juan Alday (20/04/2023)

        """
        
        #Selecting the required atmosphere
        #################################################################
        
        self.AtmosphereX.NLOCATIONS = 1
        
        self.AtmosphereX.LATITUDE = self.Atmosphere.LATITUDE[ILOC]
        self.AtmosphereX.LONGITUDE = self.Atmosphere.LONGITUDE[ILOC]
        self.AtmosphereX.RADIUS = self.Atmosphere.RADIUS[ILOC]
        self.AtmosphereX.edit_H(self.Atmosphere.H[:,ILOC])
        self.AtmosphereX.edit_P(self.Atmosphere.P[:,ILOC])
        self.AtmosphereX.edit_T(self.Atmosphere.T[:,ILOC])
        self.AtmosphereX.edit_VMR(self.Atmosphere.VMR[:,:,ILOC])
        self.AtmosphereX.GRAV = self.Atmosphere.GRAV[:,ILOC]
        self.AtmosphereX.MOLWT = self.Atmosphere.MOLWT[:,ILOC]
        
        if self.Atmosphere.NDUST>0:
            self.AtmosphereX.edit_DUST(self.Atmosphere.DUST[:,:,ILOC])
            
        
        #Selecting the required surface
        ##################################################################

        if self.SurfaceX.GASGIANT==False: #Checking if there is surface

            self.SurfaceX.NLOCATIONS = 1
            
            self.SurfaceX.LATITUDE = self.Surface.LATITUDE[ILOC]
            self.SurfaceX.LONGITUDE = self.Surface.LONGITUDE[ILOC]
            self.SurfaceX.TSURF = self.Surface.TSURF[ILOC]
            
            self.SurfaceX.edit_EMISSIVITY(self.Surface.EMISSIVITY[:,ILOC])
            
            #Checking if it is a Hapke surface
            if self.SurfaceX.LOWBC==LowerBoundaryConditionEnum.HAPKE:
            
                self.SurfaceX.edit_SGLALB(self.Surface.SGLALB[:,ILOC])
                self.SurfaceX.edit_BS0(self.Surface.BS0[:,ILOC])
                self.SurfaceX.edit_hs(self.Surface.hs[:,ILOC])
                self.SurfaceX.edit_BC0(self.Surface.BC0[:,ILOC])
                self.SurfaceX.edit_hc(self.Surface.hc[:,ILOC])
                self.SurfaceX.edit_K(self.Surface.K[:,ILOC])
                self.SurfaceX.edit_ROUGHNESS(self.Surface.ROUGHNESS[:,ILOC])
                self.SurfaceX.edit_G1(self.Surface.G2[:,ILOC])
                self.SurfaceX.edit_G2(self.Surface.G1[:,ILOC])
                self.SurfaceX.edit_F(self.Surface.F[:,ILOC])
            
        
        #Selecting the required Layer
        ##################################################
        
        self.LayerX.RADIUS = self.Layer.RADIUS[ILOC]
        _lgr.info('CIRSrad :: Downwards flux calculation at the bottom of the atmosphere')

    ###############################################################################################

    def calc_path(
            self,
            Atmosphere=None,
            Scatter=None,
            Measurement=None,
            Layer=None
    ):

        """
            FUNCTION NAME : calc_path()

            DESCRIPTION : Based on the flags read in the different NEMESIS files (e.g., .fla, .set files),
                        different parameters in the Path class are changed to perform correctly
                        the radiative transfer calculations

            INPUTS : None

            OPTIONAL INPUTS:

                Atmosphere :: Python class defining the reference atmosphere (Default : self.AtmosphereX)
                Scatter :: Python class defining the parameters required for scattering calculations (Default : self.ScatterX)
                Measurement :: Python class defining the measurements and observations (Default : self.MeasurementX)
                Layer :: Python class defining the atmospheric layering scheme for the calculation (Default : self.LayerX)

            UPDATES ATTRIBUTE:

                self.PathX :: Python class defining the calculation type and the path

            CALLING SEQUENCE:

                Layer,Path = calc_path(Atmosphere,Scatter,Layer)

            MODIFICATION HISTORY : Juan Alday (15/03/2021)
        """

        from archnemesis import AtmCalc_0,Path_0

        #Initialise variables
        if Atmosphere is None:
            Atmosphere = self.AtmosphereX
        if Scatter is None:
            Scatter = self.ScatterX
        if Measurement is None:
            Measurement = self.MeasurementX
        if Layer is None:
            Layer = self.LayerX

        #Based on the new reference atmosphere, we split the atmosphere into layers
        ################################################################################

        #Limb or nadir observation?
        #Is observation at limb? (coded with -ve emission angle where sol_ang is then the tangent altitude)

        Layer.LAYANG = 0.0
        if Scatter.EMISS_ANG<0.0:
            Layer.LAYHT = Scatter.SOL_ANG * 1.0e3
            Layer.LAYANG = 90.0

        Layer.DUST_UNITS_FLAG = Atmosphere.DUST_UNITS_FLAG

        Layer.calc_layering(
            H=Atmosphere.H,
            P=Atmosphere.P,
            T=Atmosphere.T,
            ID=Atmosphere.ID,
            VMR=Atmosphere.VMR,
            DUST=Atmosphere.DUST,
            PARAH2=Atmosphere.PARAH2,
            MOLWT=Atmosphere.MOLWT
        )
        
        #Setting the flags for the Path and calculation types
        ##############################################################################

        
        path_calc = PathCalcEnum.PLANCK_FUNCTION_AT_BIN_CENTRE
        path_observer_pointing = PathObserverPointingEnum.DISK 
        
        if Scatter.EMISS_ANG >= 0.0:
            path_observer_pointing = PathObserverPointingEnum.NADIR
            angle = Scatter.EMISS_ANG
            botlay = 0
        else:
            path_observer_pointing = PathObserverPointingEnum.LIMB
            angle = 90.0
            botlay = 0

        if Scatter.ISCAT == ScatteringCalculationModeEnum.THERMAL_EMISSION:
            if Measurement.IFORM == SpectraUnitEnum.Atmospheric_transmission:
                pass
            else:
                path_calc |= PathCalcEnum.THERMAL_EMISSION
        elif Scatter.ISCAT == ScatteringCalculationModeEnum.MULTIPLE_SCATTERING:
            path_calc |= PathCalcEnum.MULTIPLE_SCATTERING
        elif Scatter.ISCAT == ScatteringCalculationModeEnum.INTERNAL_RADIATION_FIELD:
            path_calc |= PathCalcEnum.MULTIPLE_SCATTERING | PathCalcEnum.NEAR_LIMB
        elif Scatter.ISCAT == ScatteringCalculationModeEnum.SINGLE_SCATTERING_PLANE_PARALLEL:
            path_calc |= PathCalcEnum.SINGLE_SCATTERING_PLANE_PARALLEL
        elif Scatter.ISCAT == ScatteringCalculationModeEnum.SINGLE_SCATTERING_SPHERICAL:
            path_calc |= PathCalcEnum.SINGLE_SCATTERING_SPHERICAL
        elif Scatter.ISCAT == ScatteringCalculationModeEnum.INTERNAL_NET_FJLUX:
            angle = 0.0
            path_calc |= PathCalcEnum.MULTIPLE_SCATTERING | PathCalcEnum.NET_FLUX
        elif Scatter.ISCAT == ScatteringCalculationModeEnum.DOWNWARD_BOTTOM_FLUX:
            angle = 0.0
            path_calc |= PathCalcEnum.MULTIPLE_SCATTERING | PathCalcEnum.DOWNWARD_FLUX
        else:
            raise ValueError('error in calc_path :: selected ISCAT has not been implemented yet')


        #_lgr.info(PRESS/101235.)
        #raise ValueError()


        #Performing the calculation of the atmospheric path
        ##############################################################################

        #Based on the atmospheric layering, we calculate each atmospheric path (at each tangent height)
        #NCALC = 1    #Number of calculations (geometries) to be performed
        AtmCalc_List = []
        # Explicit limb angles are 90 degrees at the tangent layer, independent of .zen.
        iAtmCalc = AtmCalc_0(
            Layer,
            path_observer_pointing=path_observer_pointing,
            IPZEN=(Measurement.IPZEN if Scatter.EMISS_ANG >= 0.0
                   else ZenithAngleOriginEnum.BOTTOM),
            BOTLAY=botlay,
            ANGLE=angle,
            EMISS_ANG=Scatter.EMISS_ANG,
            SOL_ANG=Scatter.SOL_ANG,
            AZI_ANG=Scatter.AZI_ANG,
            path_calc=path_calc,
        )
        AtmCalc_List.append(iAtmCalc)

        #We initialise the total Path class, indicating that the calculations can be combined
        self.PathX = Path_0(AtmCalc_List,COMBINE=True)

    ###############################################################################################

    def calc_pathg(self,Atmosphere=None,Scatter=None,Measurement=None,Layer=None):

        """
        FUNCTION NAME : calc_pathg()

        DESCRIPTION : Based on the flags read in the different NEMESIS files (e.g., .fla, .set files),
                    different parameters in the Path class are changed to perform correctly
                    the radiative transfer calculations. This version also computes the matrices relating
                    the properties of each layer (Layer) with the properties of the input profiles (Atmosphere)

        INPUTS : None

        OPTIONAL INPUTS:

            Atmosphere :: Python class defining the reference atmosphere (Default : self.AtmosphereX)
            Scatter :: Python class defining the parameters required for scattering calculations (Default : self.ScatterX)
            Measurement :: Python class defining the measurements and observations (Default : self.MeasurementX)
            Layer :: Python class defining the atmospheric layering scheme for the calculation (Default : self.LayerX)

        OUTPUTS :

            self.PathX :: Python class defining the calculation type and the path

        CALLING SEQUENCE:

            Layer,Path = calc_pathg(Atmosphere,Scatter,Layer)

        MODIFICATION HISTORY : Juan Alday (15/03/2021)
        """

        
        #import numpy as np

        #Initialise variables
        if Atmosphere is None:
            Atmosphere = self.AtmosphereX
        if Scatter is None:
            Scatter = self.ScatterX
        if Measurement is None:
            Measurement = self.MeasurementX
        if Layer is None:
            Layer = self.LayerX

        #Based on the new reference atmosphere, we split the atmosphere into layers
        ################################################################################

        #Limb or nadir observation?
        #Is observation at limb? (coded with -ve emission angle where sol_ang is then the tangent altitude)

        Layer.LAYANG = 0.0
        if Scatter.EMISS_ANG<0.0:
            Layer.LAYHT = Scatter.SOL_ANG * 1.0e3
            Layer.LAYANG = 90.0

        Layer.DUST_UNITS_FLAG = Atmosphere.DUST_UNITS_FLAG

        Layer.calc_layeringg(H=Atmosphere.H,P=Atmosphere.P,T=Atmosphere.T, ID=Atmosphere.ID,VMR=Atmosphere.VMR, DUST=Atmosphere.DUST, PARAH2=Atmosphere.PARAH2, MOLWT=Atmosphere.MOLWT, **self.hydrostatic_height_derivatives(Atmosphere))

        #Setting the flags for the Path and calculation types
        ##############################################################################
        
        path_calc = PathCalcEnum.PLANCK_FUNCTION_AT_BIN_CENTRE
        path_observer_pointing = PathObserverPointingEnum.DISK

        if Scatter.EMISS_ANG>=0.0:
            path_observer_pointing = PathObserverPointingEnum.NADIR
            angle=Scatter.EMISS_ANG
            botlay=0
        else:
            path_observer_pointing = PathObserverPointingEnum.LIMB
            angle=90.0
            botlay=0
        
        if Scatter.ISCAT == ScatteringCalculationModeEnum.THERMAL_EMISSION:
            if Measurement.IFORM == SpectraUnitEnum.Atmospheric_transmission:
                pass
            else:
                path_calc |= PathCalcEnum.THERMAL_EMISSION
        elif Scatter.ISCAT == ScatteringCalculationModeEnum.MULTIPLE_SCATTERING:
            path_calc |= PathCalcEnum.MULTIPLE_SCATTERING
        elif Scatter.ISCAT == ScatteringCalculationModeEnum.INTERNAL_RADIATION_FIELD:
            path_calc |= PathCalcEnum.MULTIPLE_SCATTERING | PathCalcEnum.NEAR_LIMB
        elif Scatter.ISCAT == ScatteringCalculationModeEnum.SINGLE_SCATTERING_PLANE_PARALLEL:
            path_calc |= PathCalcEnum.SINGLE_SCATTERING_PLANE_PARALLEL
        elif Scatter.ISCAT == ScatteringCalculationModeEnum.SINGLE_SCATTERING_SPHERICAL:
            path_calc |= PathCalcEnum.SINGLE_SCATTERING_SPHERICAL
        else:
            raise ValueError('error in calc_pathg :: selected ISCAT has not been implemented yet')


        #Performing the calculation of the atmospheric path
        ##############################################################################

        #Based on the atmospheric layering, we calculate each atmospheric path (at each tangent height)
        #NCALC = 1    #Number of calculations (geometries) to be performed
        AtmCalc_List = []
        # Explicit limb angles are 90 degrees at the tangent layer, independent of .zen.
        iAtmCalc = AtmCalc_0(
            Layer,
            path_observer_pointing = path_observer_pointing,
            BOTLAY=botlay,
            ANGLE=angle,
            IPZEN=(Measurement.IPZEN if Scatter.EMISS_ANG >= 0.0
                   else ZenithAngleOriginEnum.BOTTOM),
            EMISS_ANG=Scatter.EMISS_ANG,
            SOL_ANG=Scatter.SOL_ANG,
            AZI_ANG=Scatter.AZI_ANG,
            path_calc=path_calc,
        )
        AtmCalc_List.append(iAtmCalc)

        #We initialise the total Path class, indicating that the calculations can be combined
        self.PathX = Path_0(AtmCalc_List,COMBINE=True)

    ###############################################################################################

    def calc_path_SO(self,Atmosphere=None,Scatter=None,Measurement=None,Layer=None):

        """
        FUNCTION NAME : calc_path_SO()

        DESCRIPTION : Based on the flags read in the different NEMESIS files (e.g., .fla, .set files),
                      different parameters in the Path class are changed to perform correctly
                      the radiative transfer calculations

        INPUTS : None

        OPTIONAL INPUTS:

            Atmosphere :: Python class defining the reference atmosphere (Default : self.AtmosphereX)
            Scatter :: Python class defining the parameters required for scattering calculations (Default : self.ScatterX)
            Measurement :: Python class defining the measurements and observations (Default : self.MeasurementX)
            Layer :: Python class defining the atmospheric layering scheme for the calculation (Default : self.LayerX)

        OUTPUTS :

            self.PathX :: Python class defining the calculation type and the path

        CALLING SEQUENCE:

            ForwardModel.calc_path_SO()

        MODIFICATION HISTORY : Juan Alday (15/03/2021)
        """

        from archnemesis import AtmCalc_0,Path_0

        #Initialise variables
        if Atmosphere is None:
            Atmosphere = self.AtmosphereX
        if Scatter is None:
            Scatter = self.ScatterX
        if Measurement is None:
            Measurement = self.MeasurementX
        if Layer is None:
            Layer = self.LayerX

        #Based on the new reference atmosphere, we split the atmosphere into layers
        ################################################################################

        #Limb or nadir observation?
        #Is observation at limb? (coded with -ve emission angle where sol_ang is then the tangent altitude)

        #Based on the new reference atmosphere, we split the atmosphere into layers
        #In solar occultation LAYANG = 90.0
        Layer.LAYANG = 90.0
        
        #Calculating the atmospheric layering
        Layer.DUST_UNITS_FLAG = Atmosphere.DUST_UNITS_FLAG
        Layer.calc_layering(H=Atmosphere.H,P=Atmosphere.P,T=Atmosphere.T, ID=Atmosphere.ID, VMR=Atmosphere.VMR, DUST=Atmosphere.DUST, PARAH2=Atmosphere.PARAH2, MOLWT=Atmosphere.MOLWT)

        #Based on the atmospheric layerinc, we calculate each required atmospheric path to model the measurements
        #############################################################################################################

        #Calculating the required paths that need to be calculated
        ITANHE = []
        for igeom in range(Measurement.NGEOM):

            ibase = np.argmin(np.abs(Layer.BASEH/1.0e3-Measurement.TANHE[igeom]))
            base0 = Layer.BASEH[ibase]/1.0e3
            
            if base0<=Measurement.TANHE[igeom]:
                ibasel = ibase
                ibaseh = ibase + 1
                if ibaseh==Layer.NLAY:
                    ibaseh = ibase
            else:
                ibasel = ibase - 1
                ibaseh = ibase

            ITANHE.append(ibasel)
            ITANHE.append(ibaseh)

        ITANHE = np.unique(ITANHE)

        NCALC = len(ITANHE)    #Number of calculations (geometries) to be performed
        AtmCalc_List = []
        for ICALC in range(NCALC):
            iAtmCalc = AtmCalc_0(
                Layer,
                path_observer_pointing=PathObserverPointingEnum.LIMB,
                BOTLAY=ITANHE[ICALC],
                ANGLE=90.0,
                IPZEN=ZenithAngleOriginEnum.BOTTOM,
                path_calc=PathCalcEnum.PLANCK_FUNCTION_AT_BIN_CENTRE,
            )
            AtmCalc_List.append(iAtmCalc)

        #We initialise the total Path class, indicating that the calculations can be combined
        self.PathX = Path_0(AtmCalc_List,COMBINE=True)

    ###############################################################################################

    def calc_pathg_SO(self,Atmosphere=None,Scatter=None,Measurement=None,Layer=None):

        """
        FUNCTION NAME : calc_pathg_SO()

        DESCRIPTION : Based on the flags read in the different NEMESIS files (e.g., .fla, .set files),
                  different parameters in the Path class are changed to perform correctly
                  the radiative transfer calculations. This version also computes the matrices relating
                  the properties of each layer (Layer) with the properties of the input profiles (Atmosphere)

        INPUTS : None

        OPTIONAL INPUTS:

            Atmosphere :: Python class defining the reference atmosphere (Default : self.AtmosphereX)
            Scatter :: Python class defining the parameters required for scattering calculations (Default : self.ScatterX)
            Measurement :: Python class defining the measurements and observations (Default : self.MeasurementX)
            Layer :: Python class defining the atmospheric layering scheme for the calculation (Default : self.LayerX)

        OUTPUTS :

            self.PathX :: Python class defining the calculation type and the path

        CALLING SEQUENCE:

            Layer,Path = calc_pathg(Atmosphere,Scatter,Layer)

        MODIFICATION HISTORY : Juan Alday (15/03/2021)
        """

        from archnemesis import AtmCalc_0,Path_0

        #Initialise variables
        if Atmosphere is None:
            Atmosphere = self.AtmosphereX
        if Scatter is None:
            Scatter = self.ScatterX
        if Measurement is None:
            Measurement = self.MeasurementX
        if Layer is None:
            Layer = self.LayerX


        #Based on the new reference atmosphere, we split the atmosphere into layers
        ################################################################################

        #Limb or nadir observation?
        #Is observation at limb? (coded with -ve emission angle where sol_ang is then the tangent altitude)

        #Based on the new reference atmosphere, we split the atmosphere into layers
        #In solar occultation LAYANG = 90.0
        Layer.LAYANG = 90.0

        #Calculating the atmospheric layering
        Layer.DUST_UNITS_FLAG = Atmosphere.DUST_UNITS_FLAG
        Layer.calc_layeringg(H=Atmosphere.H,P=Atmosphere.P,T=Atmosphere.T, ID=Atmosphere.ID,VMR=Atmosphere.VMR, DUST=Atmosphere.DUST, PARAH2=Atmosphere.PARAH2, MOLWT=Atmosphere.MOLWT, **self.hydrostatic_height_derivatives(Atmosphere))

        #Based on the atmospheric layerinc, we calculate each required atmospheric path to model the measurements
        #############################################################################################################

        #Calculating the required paths that need to be calculated
        ITANHE = []
        for igeom in range(Measurement.NGEOM):

            ibase = np.argmin(np.abs(Layer.BASEH/1.0e3-Measurement.TANHE[igeom]))
            base0 = Layer.BASEH[ibase]/1.0e3
            
            if base0<=Measurement.TANHE[igeom]:
                ibasel = ibase
                ibaseh = ibase + 1
                if ibaseh==Layer.NLAY:
                    ibaseh = ibase
            else:
                ibasel = ibase - 1
                ibaseh = ibase

            ITANHE.append(ibasel)
            ITANHE.append(ibaseh)

        ITANHE = np.unique(ITANHE)

        NCALC = len(ITANHE)    #Number of calculations (geometries) to be performed
        AtmCalc_List = []
        for ICALC in range(NCALC):
            iAtmCalc = AtmCalc_0(
                Layer,
                path_observer_pointing = PathObserverPointingEnum.LIMB,
                BOTLAY=ITANHE[ICALC],
                ANGLE=90.0,
                IPZEN=ZenithAngleOriginEnum.BOTTOM,
                path_calc = PathCalcEnum.PLANCK_FUNCTION_AT_BIN_CENTRE,
            )
            AtmCalc_List.append(iAtmCalc)

        #We initialise the total Path class, indicating that the calculations can be combined
        self.PathX = Path_0(AtmCalc_List,COMBINE=True)

    ###############################################################################################

    def calc_path_L(self,Atmosphere=None,Scatter=None,Measurement=None,Layer=None):

        """
        FUNCTION NAME : calc_path_L()

        DESCRIPTION : Based on the flags read in the different NEMESIS files (e.g., .fla, .set files),
                      different parameters in the Path class are changed to perform correctly
                      the radiative transfer calculations

        INPUTS : None

        OPTIONAL INPUTS:

            Atmosphere :: Python class defining the reference atmosphere (Default : self.AtmosphereX)
            Scatter :: Python class defining the parameters required for scattering calculations (Default : self.ScatterX)
            Measurement :: Python class defining the measurements and observations (Default : self.MeasurementX)
            Layer :: Python class defining the atmospheric layering scheme for the calculation (Default : self.LayerX)

        OUTPUTS :

            self.PathX :: Python class defining the calculation type and the path

        CALLING SEQUENCE:

            ForwardModel.calc_path_L()

        MODIFICATION HISTORY : Juan Alday (08/05/2025)
        """

        from archnemesis import AtmCalc_0,Path_0

        #Initialise variables
        if Atmosphere is None:
            Atmosphere = self.AtmosphereX
        if Scatter is None:
            Scatter = self.ScatterX
        if Measurement is None:
            Measurement = self.MeasurementX
        if Layer is None:
            Layer = self.LayerX

        #Based on the new reference atmosphere, we split the atmosphere into layers
        ################################################################################

        #Limb or nadir observation?
        #Is observation at limb? (coded with -ve emission angle where sol_ang is then the tangent altitude)

        #Based on the new reference atmosphere, we split the atmosphere into layers
        #In solar occultation LAYANG = 90.0
        Layer.LAYANG = 90.0
        
        #Calculating the atmospheric layering
        Layer.DUST_UNITS_FLAG = Atmosphere.DUST_UNITS_FLAG
        Layer.calc_layering(H=Atmosphere.H,P=Atmosphere.P,T=Atmosphere.T, ID=Atmosphere.ID, VMR=Atmosphere.VMR, DUST=Atmosphere.DUST, PARAH2=Atmosphere.PARAH2, MOLWT=Atmosphere.MOLWT)

        #Based on the atmospheric layerinc, we calculate each required atmospheric path to model the measurements
        #############################################################################################################

        #Calculating the required paths that need to be calculated
        ITANHE = []
        for igeom in range(Measurement.NGEOM):

            ibase = np.argmin(np.abs(Layer.BASEH/1.0e3-Measurement.TANHE[igeom]))
            base0 = Layer.BASEH[ibase]/1.0e3
            
            if base0<=Measurement.TANHE[igeom]:
                ibasel = ibase
                ibaseh = ibase + 1
                if ibaseh==Layer.NLAY:
                    ibaseh = ibase
            else:
                ibasel = ibase - 1
                ibaseh = ibase

            ITANHE.append(ibasel)
            ITANHE.append(ibaseh)

        ITANHE = np.unique(ITANHE)

        NCALC = len(ITANHE)    #Number of calculations (geometries) to be performed
        AtmCalc_List = []
        for ICALC in range(NCALC):
            #iAtmCalc = AtmCalc_0(Layer,LIMB=True,BOTLAY=ITANHE[ICALC],ANGLE=90.0,IPZEN=0,THERM=True)
            iAtmCalc = AtmCalc_0(
                Layer,
                path_observer_pointing = PathObserverPointingEnum.LIMB,
                BOTLAY=ITANHE[ICALC],
                ANGLE=90.0,
                IPZEN=ZenithAngleOriginEnum.BOTTOM,
                path_calc = PathCalcEnum.THERMAL_EMISSION,
            )
            AtmCalc_List.append(iAtmCalc)

        #We initialise the total Path class, indicating that the calculations can be combined
        self.PathX = Path_0(AtmCalc_List,COMBINE=True)

    ###############################################################################################

    def calc_pathg_L(self,Atmosphere=None,Scatter=None,Measurement=None,Layer=None):

        """
        FUNCTION NAME : calc_pathg_L()

        DESCRIPTION : Based on the flags read in the different NEMESIS files (e.g., .fla, .set files),
                  different parameters in the Path class are changed to perform correctly
                  the radiative transfer calculations. This version also computes the matrices relating
                  the properties of each layer (Layer) with the properties of the input profiles (Atmosphere)

        INPUTS : None

        OPTIONAL INPUTS:

            Atmosphere :: Python class defining the reference atmosphere (Default : self.AtmosphereX)
            Scatter :: Python class defining the parameters required for scattering calculations (Default : self.ScatterX)
            Measurement :: Python class defining the measurements and observations (Default : self.MeasurementX)
            Layer :: Python class defining the atmospheric layering scheme for the calculation (Default : self.LayerX)

        OUTPUTS :

            self.PathX :: Python class defining the calculation type and the path

        CALLING SEQUENCE:

            Layer,Path = calc_pathg(Atmosphere,Scatter,Layer)

        MODIFICATION HISTORY : Juan Alday (15/03/2021)
        """

        from archnemesis import AtmCalc_0,Path_0

        #Initialise variables
        if Atmosphere is None:
            Atmosphere = self.AtmosphereX
        if Scatter is None:
            Scatter = self.ScatterX
        if Measurement is None:
            Measurement = self.MeasurementX
        if Layer is None:
            Layer = self.LayerX


        #Based on the new reference atmosphere, we split the atmosphere into layers
        ################################################################################

        #Limb or nadir observation?
        #Is observation at limb? (coded with -ve emission angle where sol_ang is then the tangent altitude)

        #Based on the new reference atmosphere, we split the atmosphere into layers
        #In solar occultation LAYANG = 90.0
        Layer.LAYANG = 90.0

        #Calculating the atmospheric layering
        Layer.DUST_UNITS_FLAG = Atmosphere.DUST_UNITS_FLAG
        Layer.calc_layeringg(H=Atmosphere.H,P=Atmosphere.P,T=Atmosphere.T, ID=Atmosphere.ID,VMR=Atmosphere.VMR, DUST=Atmosphere.DUST, PARAH2=Atmosphere.PARAH2, MOLWT=Atmosphere.MOLWT, **self.hydrostatic_height_derivatives(Atmosphere))

        #Based on the atmospheric layerinc, we calculate each required atmospheric path to model the measurements
        #############################################################################################################

        #Calculating the required paths that need to be calculated
        ITANHE = []
        for igeom in range(Measurement.NGEOM):

            ibase = np.argmin(np.abs(Layer.BASEH/1.0e3-Measurement.TANHE[igeom]))
            base0 = Layer.BASEH[ibase]/1.0e3
            
            if base0<=Measurement.TANHE[igeom]:
                ibasel = ibase
                ibaseh = ibase + 1
                if ibaseh==Layer.NLAY:
                    ibaseh = ibase
            else:
                ibasel = ibase - 1
                ibaseh = ibase

            ITANHE.append(ibasel)
            ITANHE.append(ibaseh)

        ITANHE = np.unique(ITANHE)

        NCALC = len(ITANHE)    #Number of calculations (geometries) to be performed
        AtmCalc_List = []
        for ICALC in range(NCALC):
            #iAtmCalc = AtmCalc_0(Layer,LIMB=True,BOTLAY=ITANHE[ICALC],ANGLE=90.0,IPZEN=0,THERM=True)
            iAtmCalc = AtmCalc_0(
                Layer,
                path_observer_pointing = PathObserverPointingEnum.LIMB,
                BOTLAY=ITANHE[ICALC],
                ANGLE=90.0,
                IPZEN=ZenithAngleOriginEnum.BOTTOM,
                path_calc = PathCalcEnum.THERMAL_EMISSION,
            )
            AtmCalc_List.append(iAtmCalc)

        #We initialise the total Path class, indicating that the calculations can be combined
        self.PathX = Path_0(AtmCalc_List,COMBINE=True)

    ###############################################################################################

    def calc_path_C(self,Atmosphere=None,Scatter=None,Measurement=None,Layer=None):

        """
        FUNCTION NAME : calc_path_C()

        DESCRIPTION : Based on the flags read in the different NEMESIS files (e.g., .fla, .set files),
                    different parameters in the Path class are changed to perform correctly
                    the radiative transfer calculations
                    
                    Version defined for an observer looking either up or down at different angles
                    For example:
                        - Observer on the surface looking up at different geometries (sky brightness)
                        - Observer on space looking down at different parts of the planet (assumed to be the same atm and surface across the whole planet)

        INPUTS : None

        OPTIONAL INPUTS:

            Atmosphere :: Python class defining the reference atmosphere (Default : self.AtmosphereX)
            Scatter :: Python class defining the parameters required for scattering calculations (Default : self.ScatterX)
            Measurement :: Python class defining the measurements and observations (Default : self.MeasurementX)
            Layer :: Python class defining the atmospheric layering scheme for the calculation (Default : self.LayerX)

        OUTPUTS :

            self.PathX :: Python class defining the calculation type and the path

        CALLING SEQUENCE:

            Layer,Path = calc_path_C(Atmosphere,Scatter,Layer)

        MODIFICATION HISTORY : Juan Alday (15/03/2021)
        """

        from archnemesis import AtmCalc_0,Path_0

        #Initialise variables
        if Atmosphere is None:
            Atmosphere = self.AtmosphereX
        if Scatter is None:
            Scatter = self.ScatterX
        if Measurement is None:
            Measurement = self.MeasurementX
        if Layer is None:
            Layer = self.LayerX
            
        #Checking that all emission angles in Measurement are set for an upward-looking instrument
        emi = Measurement.EMISS_ANG[:,0]
        if all(value > 90 for value in emi):
            _lgr.info('calc_path_C :: All geometries are upward-looking.')
        elif all(value < 90 for value in emi):
            _lgr.info('calc_path_C :: All geometries are downward-looking.')
        else:
            raise ValueError('error in calc_path_C :: All geometries must be either upward-looking or downward-loong in this version (i.e. EMISS_ANG>90 or EMISS_ANG<90)')  
        
        #Checking that multiple scattering is turned on
        if Scatter.ISCAT != ScatteringCalculationModeEnum.MULTIPLE_SCATTERING:
            raise ValueError(f'error in calc_path_C :: This version of the code is meant to use multiple scattering (ISCAT={ScatteringCalculationModeEnum(1)})')

        #Checking that there is only 1 NAV per geometry
        for iGEOM in range(Measurement.NGEOM):
            if Measurement.NAV[iGEOM]>1:
                raise ValueError('error in calc_path_C :: In this version we only allow 1 NAV per geometry')

        #Checking that the solar zenith angle is the same in all geometries
        #sza = np.unique(Measurement.SOL_ANG[:,0])
        #if len(sza)>1:
        #    raise ValueError('error in calc_path_COMBINED :: The solar zenith angle is expected to be the same for all geometries')
        

        Scatter.EMISS_ANG = Measurement.EMISS_ANG[0,0]
        Scatter.SOL_ANG = Measurement.SOL_ANG[0,0]
        Scatter.AZI_ANG = Measurement.AZI_ANG[0,0]

        #Based on the new reference atmosphere, we split the atmosphere into layers
        ################################################################################

        #Limb or nadir observation?
        #Is observation at limb? (coded with -ve emission angle where sol_ang is then the tangent altitude)

        Layer.LAYANG = 0.0
        if Scatter.EMISS_ANG<0.0:
            Layer.LAYHT = Scatter.SOL_ANG * 1.0e3
            Layer.LAYANG = 90.0

        #Calculating the atmospheric layering
        Layer.DUST_UNITS_FLAG = Atmosphere.DUST_UNITS_FLAG
        Layer.calc_layering(H=Atmosphere.H,P=Atmosphere.P,T=Atmosphere.T, ID=Atmosphere.ID, VMR=Atmosphere.VMR, DUST=Atmosphere.DUST, PARAH2=Atmosphere.PARAH2, MOLWT=Atmosphere.MOLWT)

        #Setting the flags for the Path and calculation types
        ############################################################################## 

        
        path_observer_pointing = PathObserverPointingEnum.DISK
        path_calc = PathCalcEnum.MULTIPLE_SCATTERING | PathCalcEnum.PLANCK_FUNCTION_AT_BIN_CENTRE
        #Nadir observation
        if Scatter.EMISS_ANG>=0.0:
            path_observer_pointing = PathObserverPointingEnum.NADIR 
            #angle=Scatter.EMISS_ANG


        #Performing the calculation of the atmospheric path
        ##############################################################################

        #Based on the atmospheric layering, we calculate each atmospheric path (at each tangent height)
        #NCALC = Measurement.NGEOM    #Number of calculations (geometries) to be performed
        AtmCalc_List = []
        
        for iGEOM in range(Measurement.NGEOM):
            iAtmCalc = AtmCalc_0(
                Layer,
                path_observer_pointing=path_observer_pointing,
                BOTLAY=0,
                ANGLE=0.,
                IPZEN=ZenithAngleOriginEnum.BOTTOM,
                EMISS_ANG=Measurement.EMISS_ANG[iGEOM, 0],
                SOL_ANG=Measurement.SOL_ANG[iGEOM, 0],
                AZI_ANG=Measurement.AZI_ANG[iGEOM, 0],
                path_calc=path_calc,
            )
            AtmCalc_List.append(iAtmCalc)
            
        #We initialise the total Path class, indicating that the calculations can be combined
        self.PathX = Path_0(AtmCalc_List,COMBINE=True)

    ###############################################################################################

    def calc_path_PT(self,Atmosphere=None,Scatter=None,Measurement=None,Layer=None):

        """
        FUNCTION NAME : calc_path_PT()

        DESCRIPTION : Based on the flags read in the different NEMESIS files (e.g., .fla, .set files),
                      different parameters in the Path class are changed to perform correctly
                      the radiative transfer calculations
                      
                      This is the version of the path calculations for planetary transits

        INPUTS : None

        OPTIONAL INPUTS:

            Atmosphere :: Python class defining the reference atmosphere (Default : self.AtmosphereX)
            Scatter :: Python class defining the parameters required for scattering calculations (Default : self.ScatterX)
            Measurement :: Python class defining the measurements and observations (Default : self.MeasurementX)
            Layer :: Python class defining the atmospheric layering scheme for the calculation (Default : self.LayerX)

        OUTPUTS :

            self.PathX :: Python class defining the calculation type and the path

        CALLING SEQUENCE:

            ForwardModel.calc_path_PT()

        MODIFICATION HISTORY : Juan Alday (15/03/2021)
        """

        from archnemesis import AtmCalc_0,Path_0

        #Initialise variables
        if Atmosphere is None:
            Atmosphere = self.AtmosphereX
        if Scatter is None:
            Scatter = self.ScatterX
        if Measurement is None:
            Measurement = self.MeasurementX
        if Layer is None:
            Layer = self.LayerX

        #Based on the new reference atmosphere, we split the atmosphere into layers
        ################################################################################

        #Limb or nadir observation?
        #Is observation at limb? (coded with -ve emission angle where sol_ang is then the tangent altitude)

        #Based on the new reference atmosphere, we split the atmosphere into layers
        #In solar occultation LAYANG = 90.0
        Layer.LAYANG = 90.0
        
        #Calculating the atmospheric layering
        Layer.DUST_UNITS_FLAG = Atmosphere.DUST_UNITS_FLAG
        Layer.calc_layeringg(H=Atmosphere.H,P=Atmosphere.P,T=Atmosphere.T, ID=Atmosphere.ID, VMR=Atmosphere.VMR, DUST=Atmosphere.DUST, PARAH2=Atmosphere.PARAH2, MOLWT=Atmosphere.MOLWT, **self.hydrostatic_height_derivatives(Atmosphere))

        #Based on the atmospheric layering, we calculate each required atmospheric path to model the measurements
        #############################################################################################################

        NCALC = Layer.NLAY - 1    #Number of calculations (geometries) to be performed
        AtmCalc_List = []
        for ICALC in range(NCALC):
            iAtmCalc = AtmCalc_0(
                Layer,
                path_observer_pointing=PathObserverPointingEnum.LIMB,
                BOTLAY=ICALC,
                ANGLE=90.0,
                IPZEN=ZenithAngleOriginEnum.BOTTOM,
                path_calc=PathCalcEnum.PLANCK_FUNCTION_AT_BIN_CENTRE,
            )
            AtmCalc_List.append(iAtmCalc)

        #We initialise the total Path class, indicating that the calculations can be combined
        self.PathX = Path_0(AtmCalc_List,COMBINE=True)


    ###############################################################################################
    ###############################################################################################
    # RADIATIVE TRANSFER
    ###############################################################################################
    ###############################################################################################


    ###############################################################################################
    def calculate_gaseous_line_opacity(self, return_grad=False):

        self.dTAUGAS_DLNP = None    #Rate of change of the opacity with ln(PRESS) of each layer (NWAVE,NG,NLAY)

        if self.SpectroscopyX.NGAS>0:
        
            TAUGAS = np.zeros([self.SpectroscopyX.NWAVE,self.SpectroscopyX.NG,self.LayerX.NLAY,self.SpectroscopyX.NGAS])  #Vertical opacity of each gas in each self.LayerX
            
            if return_grad:
                dTAUGAS = np.zeros([self.SpectroscopyX.NWAVE,self.SpectroscopyX.NG,self.AtmosphereX.NVMR+2+self.ScatterX.NDUST,self.LayerX.NLAY])
            else:
                dTAUGAS = None

            _lgr.debug(f'{TAUGAS.shape=}')

            
            if self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_TABLES:  #LBL-table

                #Calculating the cross sections for each gas in each self.LayerX
                if return_grad:
                    k,dkdT,dkdlnp = self.SpectroscopyX.calc_klblg(self.LayerX.NLAY,self.LayerX.PRESS/atm_to_pascal,self.LayerX.TEMP,return_dlnp=True)
                    self.dTAUGAS_DLNP = np.zeros((self.SpectroscopyX.NWAVE,self.SpectroscopyX.NG,self.LayerX.NLAY))
                else:
                    k = self.SpectroscopyX.calc_klbl(self.LayerX.NLAY,self.LayerX.PRESS/atm_to_pascal,self.LayerX.TEMP)

                for i in range(self.SpectroscopyX.NGAS):
                    IGAS = self.AtmosphereX.locate_gas(self.SpectroscopyX.ID[i],self.SpectroscopyX.ISO[i])

                    #Calculating vertical column density in each self.LayerX
                    VLOSDENS = self.LayerX.AMOUNT[:,IGAS].T * cm2_to_m2   #m-2

                    #Calculating vertical opacity for each gas in each self.LayerX
                    TAUGAS[:,0,:,i] = k[:,:,i] * VLOSDENS
                    
                    if return_grad:
                        dTAUGAS[:,0,IGAS,:] = k[:,:,i] * cm2_to_m2  #dTAUGAS/dAMOUNT (m2)
                        dTAUGAS[:,0,self.AtmosphereX.NVMR,:] = dTAUGAS[:,0,self.AtmosphereX.NVMR,:] + dkdT[:,:,i] * VLOSDENS #dTAUGAS/dT
                        self.dTAUGAS_DLNP[:,0,:] += dkdlnp[:,:,i] * VLOSDENS #dTAUGAS/dln(PRESS)

                #Combining the gaseous opacity in each self.LayerX
                TAUGAS = np.sum(TAUGAS,3) #(NWAVE,NG,NLAY)

            elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_RUNTIME:    #Online calculation of the line-by-line opacity
                
                #Calculating the amount of self and foreign broadening
                ave_vmr = np.mean((self.LayerX.PP.T / self.LayerX.PRESS),axis=1) #(NGAS) average volume mixing ratio of each gas
                amb_frac = np.ones((self.SpectroscopyX.NGAS,1), dtype=float)
                for igas in range(self.SpectroscopyX.NGAS):
                    igas_all_isotopes = np.where( self.AtmosphereX.ID==self.SpectroscopyX.ID[igas] )[0]
                    self_frac = np.sum(ave_vmr[igas_all_isotopes]) / np.sum(ave_vmr[:])
                    amb_frac[igas,0] = 1.0 - self_frac

                #Calculating the absorption cross sections
                if return_grad:
                    k,dkdT = self.SpectroscopyX.calc_klblg_online(self.LayerX.NLAY,self.LayerX.PRESS/atm_to_pascal,self.LayerX.TEMP,amb_frac=amb_frac)
                else:
                    k = self.SpectroscopyX.calc_klbl_online(self.LayerX.NLAY,self.LayerX.PRESS/atm_to_pascal,self.LayerX.TEMP,amb_frac=amb_frac)

                igas = np.empty((self.SpectroscopyX.NGAS,), dtype=int)
                for i, (mol_id, iso_id) in enumerate(zip(self.SpectroscopyX.ID,self.SpectroscopyX.ISO)):
                    igas[i] = self.AtmosphereX.locate_gas(mol_id, iso_id)

                #Calculating vertical column density in each self.LayerX
                VLOSDENS = self.LayerX.AMOUNT * cm2_to_m2   #m-2
                TAUGAS[:,0] = k * VLOSDENS[None,:,igas]
                
                if return_grad:
                    dTAUGAS[:,0,igas] = np.moveaxis(k,-1,-2)[...] * cm2_to_m2
                    dTAUGAS[:,0,self.AtmosphereX.NVMR] = np.sum(dkdT * VLOSDENS[:,igas],axis=-1) #dTAUGAS/dT
                
                #Combining the gaseous opacity in each self.LayerX
                TAUGAS = np.sum(TAUGAS,3) #(NWAVE,NG,NLAY)

            elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.K_TABLES:    #K-table
                #Calculating the k-coefficients for each gas in each self.LayerX
                if return_grad:
                    k_gas,dkgasdT,dkgasdlnp = self.SpectroscopyX.calc_kg(self.LayerX.NLAY,self.LayerX.PRESS/atm_to_pascal,self.LayerX.TEMP,return_dlnp=True) # (NWAVE,NG,NLAY,NGAS)
                else:
                    k_gas = self.SpectroscopyX.calc_k(self.LayerX.NLAY,self.LayerX.PRESS/atm_to_pascal,self.LayerX.TEMP) # (NWAVE,NG,NLAY,NGAS) 

                f_gas = np.zeros([self.SpectroscopyX.NGAS,self.LayerX.NLAY])
                #utotl = np.zeros(self.LayerX.NLAY)
                for i in range(self.SpectroscopyX.NGAS):
                    IGAS = self.AtmosphereX.locate_gas(self.SpectroscopyX.ID[i],self.SpectroscopyX.ISO[i])
                    f_gas[i,:] = self.LayerX.AMOUNT[:,IGAS] * cm2_to_m2  #Vertical column density of the radiatively active gases in cm-2

                #Combining the k-distributions of the different gases in each self.LayerX, as well as their gradients
                if return_grad:
                    #Overlap of the k-distributions with the derivatives with respect to the amounts, the temperature
                    #and ln(PRESS) of each layer (the overlap is linear in the derivatives of the k-coefficients)
                    k_layer,dk_layer = k_overlapg_fast(self.SpectroscopyX.DELG,k_gas,np.stack([dkgasdT,dkgasdlnp],axis=-1),f_gas)
                    
                    #Calculating the gradients of each self.LayerX and for each gas
                    for i in range(self.SpectroscopyX.NGAS):
                        IGAS = self.AtmosphereX.locate_gas(self.SpectroscopyX.ID[i],self.SpectroscopyX.ISO[i])
                        dTAUGAS[:,:,IGAS,:] = dk_layer[:,:,:,i] * cm2_to_m2  #dTAU/dAMOUNT (m2)

                    dTAUGAS[:,:,self.AtmosphereX.NVMR,:] = dk_layer[:,:,:,self.SpectroscopyX.NGAS] #dTAU/dT

                    #Rate of change with ln(PRESS) of each layer
                    self.dTAUGAS_DLNP = dk_layer[:,:,:,self.SpectroscopyX.NGAS+1]
                else:
                    k_layer = k_overlap_fast(self.SpectroscopyX.DELG,k_gas,f_gas)
                    
                #Calculating the opacity of each self.LayerX
                TAUGAS = k_layer #(NWAVE,NG,NLAY)
            else:
                raise NotImplementedError(f'ILBL must be either {SpectralCalculationModeEnum(0)} or {SpectralCalculationModeEnum(2)}')
            
        else:

            TAUGAS = np.zeros([self.SpectroscopyX.NWAVE,self.SpectroscopyX.NG,self.LayerX.NLAY])  #Vertical opacity of each gas in each self.LayerX
            
            if return_grad:
                dTAUGAS = np.zeros([self.SpectroscopyX.NWAVE,self.SpectroscopyX.NG,self.AtmosphereX.NVMR+2+self.ScatterX.NDUST,self.LayerX.NLAY])
            else:
                dTAUGAS = None


        return TAUGAS, dTAUGAS

    def calculate_vertical_cia_opacity(self, return_grad=False):
        if self.CIAX==None:
            TAUCIA = np.zeros((self.SpectroscopyX.NWAVE,self.LayerX.NLAY))
            dTAUCIA = None
            _lgr.info('self.CIAX not included in calculations')
        else:
            _lgr.info('Calculating self.CIAX opacity')
            TAUCIA,dTAUCIA = self.calc_tau_cia() #(NWAVE,NLAY);(NWAVE,NLAY,NVMR+2)
            self.LayerX.TAUCIA = TAUCIA
        
        return TAUCIA, dTAUCIA

    def append_gradient_rows(self, dTAUTOT_LAYINC, return_grad, include_tau_gas=True, include_tau_cia=True):
        """
            FUNCTION NAME : append_gradient_rows()

            DESCRIPTION : Appends to the derivatives of the layer optical depths the rows for the derivatives that do
                          not go through the layer properties mapped by map2pro (NVMR+2+NDUST rows). These rows are
                          carried through the radiative transfer like the others, and CIRSrad removes them from its
                          output and stores the corresponding derivatives of the spectrum in:

                            self.dSPEC_PRESS(NWAVE,NLAYIN,NPATH) :: d SPEC / d ln(PRESS) of each layer. The line opacity
                                depends on the layer pressure, which changes with the profiles (absorber-weighted
                                integration, hydrostatic heights). Mapped onto the profiles by map2pro.
                            self.dSPEC_DELH(NWAVE,NLAYIN,NPATH) :: d SPEC / d ln(DELH) of each layer. The collision-
                                induced absorption depends on the density (TOTAM/DELH), and the layer thicknesses
                                change with the profiles if the heights are in hydrostatic equilibrium. Mapped onto the
                                profiles by map2pro.
                            self.dSPEC_KEXT, self.dSPEC_KSCA(NWAVE,NPOP,NPATH) :: d SPEC / d (extinction, scattering
                                cross section) of each aerosol population with optical property derivatives
                                (self.optical_gradients), summed over layers. Used by optical_property_jacobian.

                          The rows are only included for transmission, thermal emission and multiple scattering
                          calculations, and when the corresponding layer derivatives are available (the aerosol cross
                          section rows only with optical gradients, i.e. in nemesisfmg).

            INPUTS :

                dTAUTOT_LAYINC(NWAVE,NG,NVMR+2+NDUST,NLAYIN,NPATH) :: Derivatives of the line-of-sight optical depths
                return_grad :: If False, nothing is appended
                include_tau_gas, include_tau_cia :: As in CIRSrad

            OUTPUTS :

                dTAUTOT_LAYINC(NWAVE,NG,NVMR+2+NDUST+NEXTRA,NLAYIN,NPATH) :: With the extra rows
                self.extra_rows :: Indices of the extra rows (keys 'press', 'delh', 'kext', 'ksca') and the aerosol
                                   populations of the 'kext' and 'ksca' rows ('pops')

            CALLING SEQUENCE:

                dTAUTOT_LAYINC = ForwardModel.append_gradient_rows(dTAUTOT_LAYINC, return_grad)

            MODIFICATION HISTORY : Joe Penn (26/11/2026)
        """
        self.dSPEC_PRESS = None
        self.dSPEC_DELH = None
        self.dSPEC_KEXT = None
        self.dSPEC_KSCA = None
        self.dSPEC_PHASE = None
        self.extra_rows = dict(delh=None, press=None, kext=[], ksca=[], pops=[])
        if not return_grad:
            return dTAUTOT_LAYINC

        #Only for the calculations whose gradients go through dTAUTOT_LAYINC: transmission, thermal emission and
        #multiple scattering
        IMODX = PathCalcEnum(np.unique(self.PathX.IMOD)[0])
        transmission = not ((PathCalcEnum.ABSORBTION | PathCalcEnum.THERMAL_EMISSION | PathCalcEnum.MULTIPLE_SCATTERING
                             | PathCalcEnum.SINGLE_SCATTERING_PLANE_PARALLEL) & IMODX)
        if PathCalcEnum.ABSORBTION in IMODX:
            return dTAUTOT_LAYINC
        if not (transmission or (PathCalcEnum.THERMAL_EMISSION in IMODX)
                or ((PathCalcEnum.MULTIPLE_SCATTERING in IMODX) and (PathCalcEnum.DOWNWARD_FLUX not in IMODX)
                    and (PathCalcEnum.SINGLE_SCATTERING_PLANE_PARALLEL not in IMODX))):
            return dTAUTOT_LAYINC

        NPAR = dTAUTOT_LAYINC.shape[2]
        LAYINC = self.PathX.LAYINC
        SCALE = self.PathX.SCALE
        rows = []

        #Layer pressure: d tau / d ln(PRESS) of the line opacity
        if include_tau_gas and self.dTAUGAS_DLNP is not None and self.LayerX.DLNP_T is not None:
            self.extra_rows['press'] = NPAR + len(rows)
            rows.append(self.dTAUGAS_DLNP[:,:,LAYINC] * SCALE)

        #Layer thickness: d tau / d ln(DELH) = -TAUCIA
        if include_tau_cia and self.LayerX.TAUCIA is not None and self.LayerX.DLNDELH_T is not None:
            dTAUDELH = -self.LayerX.TAUCIA[:,None,LAYINC] * SCALE     #(NWAVE,1,NLAYIN,NPATH)
            self.extra_rows['delh'] = NPAR + len(rows)
            rows.append(np.repeat(dTAUDELH, dTAUTOT_LAYINC.shape[1], axis=1))

        #Extinction cross sections of the aerosol populations: d tau / d KEXT = CONT (m-2)
        if self.optical_gradients:
            self.extra_rows['pops'] = sorted({rec['idust'] for rec in self.optical_gradients})
        for idust in self.extra_rows['pops']:
            dTAUK = self.LayerX.CONT[LAYINC,idust] * cm2_to_m2 * SCALE     #(NLAYIN,NPATH)
            self.extra_rows['kext'].append(NPAR + len(rows))
            rows.append(np.broadcast_to(dTAUK, dTAUTOT_LAYINC.shape[0:2] + dTAUK.shape))

        #Scattering cross sections: the scattering optical depth is not part of TAUTOT, so these rows are filled by
        #the multiple scattering calculation (scloud11waveg)
        for idust in self.extra_rows['pops']:
            self.extra_rows['ksca'].append(NPAR + len(rows))
            rows.append(np.zeros(dTAUTOT_LAYINC.shape[0:2] + dTAUTOT_LAYINC.shape[3:]))

        if len(rows) > 0:
            dTAUTOT_LAYINC = np.concatenate([dTAUTOT_LAYINC, np.stack(rows, axis=2)], axis=2)
        return dTAUTOT_LAYINC

    ###############################################################################################

    def calculate_layer_opacity(
            self, 
            return_grad=False,
            include_tau_gas=True,
            include_tau_dust=True,
            include_tau_cia=True
    ):
        #There will be different kinds of opacities:
        #   Line opacity due to gaseous absorption (K-tables or LBL-tables)
        #   Continuum opacity due to aerosols coming from the extinction coefficient
        #   Continuum opacity from different gases like H, NH3 (flags in .fla file)
        #   Collision-Induced Absorption
        #   Scattering opacity derived from the particle distribution and the single scattering albedo.
        #        For multiple scattering, this is passed to scattering routines

        #Defining the matrices where the derivatives will be stored
        if return_grad:
            dTAUCON = np.zeros((self.SpectroscopyX.NWAVE,self.AtmosphereX.NVMR+2+self.ScatterX.NDUST,self.LayerX.NLAY)) #(NWAVE,NLAY,NGAS+2+NDUST)
            dTAUSCA = np.zeros((self.SpectroscopyX.NWAVE,self.AtmosphereX.NVMR+2+self.ScatterX.NDUST,self.LayerX.NLAY)) #(NWAVE,NLAY,NGAS+2+NDUST)
        else:
            dTAUCON = None
            dTAUSCA = None

        #Calculating the gaseous line opacity in each layer
        ########################################################################################################
        if include_tau_gas is True:
            TAUGAS, dTAUGAS = self.calculate_gaseous_line_opacity(return_grad)
        else:
            TAUGAS = np.zeros((self.SpectroscopyX.NWAVE,self.SpectroscopyX.NG,self.LayerX.NLAY)) #(NWAVE,NG,NLAY)
            dTAUGAS = np.zeros((self.SpectroscopyX.NWAVE,self.SpectroscopyX.NG,self.AtmosphereX.NVMR+2+self.ScatterX.NDUST,self.LayerX.NLAY)) #(NWAVE,NG,NLAY,NGAS+2+NDUST)
        #print(f'TESTING :: {TAUGAS=}')
        self.LayerX.TAUGAS = TAUGAS
        
        #Calculating the continuum absorption by gaseous species
        #################################################################################################################

        #Computes a polynomial approximation to any known continuum spectra for a particular gas over a defined wavenumber region.
        #raise ValueError
        #To be done

        #Calculating the vertical opacity by CIA
        #################################################################################################################

        if include_tau_cia is True:
            TAUCIA, dTAUCIA = self.calculate_vertical_cia_opacity(return_grad)
        else:
            TAUCIA = np.zeros((self.SpectroscopyX.NWAVE,self.LayerX.NLAY)) #(NWAVE,NG,NLAY)
            dTAUCIA = np.zeros((self.SpectroscopyX.NWAVE,self.LayerX.NLAY,self.AtmosphereX.NVMR+2+self.ScatterX.NDUST)) #(NWAVE,NLAY,NGAS+2+NDUST)
        #print(f'TESTING :: {TAUCIA=}')
        
        if return_grad and dTAUCIA is not None:
            dTAUCON[:,0:self.AtmosphereX.NVMR,:] = dTAUCON[:,0:self.AtmosphereX.NVMR,:] + np.transpose(np.transpose(dTAUCIA[:,:,0:self.AtmosphereX.NVMR],axes=(2,0,1)) / (self.LayerX.TOTAM.T),axes=(1,0,2)) #dTAUCIA/dAMOUNT (m2)
            dTAUCON[:,self.AtmosphereX.NVMR,:] = dTAUCON[:,self.AtmosphereX.NVMR,:] + dTAUCIA[:,:,self.AtmosphereX.NVMR]  #dTAUCIA/dT

            flagh2p = False
            if flagh2p==True:
                dTAUCON[:,self.AtmosphereX.NVMR+1+self.ScatterX.NDUST,:] = dTAUCON[:,self.AtmosphereX.NVMR+1+self.ScatterX.NDUST,:] + dTAUCIA[:,:,6]  #dTAUCIA/dPARA-H2
        
        
        #Calculating the vertical opacity by Rayleigh scattering
        #################################################################################################################

        TAURAY,dTAURAY = self.calc_tau_rayleigh(MakePlot=False)  #(NWAVE,NLAY)
        #print(f'TESTING :: {TAURAY=}')
        self.LayerX.TAURAY = TAURAY
        self.dTAURAY = dTAURAY if return_grad else None  #Kept for the multiple scattering gradients
        
        if return_grad and (dTAURAY is not None):
            for i in range(self.AtmosphereX.NVMR):
                dTAUCON[:,i,:] = dTAUCON[:,i,:] + dTAURAY[:,:,i] #dTAURAY/dAMOUNT (m2)
        

        #Calculating the vertical opacity by aerosols from the extinction coefficient and single scattering albedo
        #################################################################################################################

        if include_tau_dust is True:
            TAUDUST1,TAUCLSCAT,dTAUDUST1,dTAUCLSCAT = self.calc_tau_dust() #(NWAVE,NLAYER,NDUST)
        else:
            TAUDUST1 = np.zeros((self.SpectroscopyX.WAVE, self.LayerX.NLAY, self.ScatterX.NDUST))
            TAUCLSCAT = np.zeros((self.SpectroscopyX.WAVE, self.LayerX.NLAY, self.ScatterX.NDUST))
            dTAUDUST1 = np.zeros((self.SpectroscopyX.WAVE, self.LayerX.NLAY, self.ScatterX.NDUST))
            dTAUCLSCAT = np.zeros((self.SpectroscopyX.WAVE, self.LayerX.NLAY, self.ScatterX.NDUST))

        #Calculating the total optical depth for the aerosols
        TAUDUST1 = np.clip(np.nan_to_num(TAUDUST1),0,1e20)
        
        _lgr.info(f"Aerosol optical depths at  {(self.SpectroscopyX.WAVE[0],' :: ',np.sum(TAUDUST1[0,:,:],axis=0))}")
        
        #Adding the opacity by the different dust populations
        TAUDUST = np.sum(TAUDUST1,2)  #(NWAVE,NLAYER) Absorption + Scattering
        TAUSCAT = np.sum(TAUCLSCAT,2)  #(NWAVE,NLAYER) Scattering
        #print(f'TESTING :: {TAUDUST=}')
        #print(f'TESTING :: {TAUSCAT=}')
        #print(f'TESTING :: {TAUCLSCAT=}')

        self.LayerX.TAUDUST = TAUDUST
        self.LayerX.TAUSCAT = TAUSCAT
        self.LayerX.TAUCLSCAT = TAUCLSCAT
        self.dTAUCLSCAT = dTAUCLSCAT if return_grad else None  #Kept for the multiple scattering gradients
        
        if return_grad:
            for i in range(self.ScatterX.NDUST):
                dTAUCON[:,self.AtmosphereX.NVMR+1+i,:] = dTAUCON[:,self.AtmosphereX.NVMR+1+i,:] + dTAUDUST1[:,:,i]  #dTAUDUST/dAMOUNT (m2)
                dTAUSCA[:,self.AtmosphereX.NVMR+1+i,:] = dTAUSCA[:,self.AtmosphereX.NVMR+1+i,:] + dTAUCLSCAT[:,:,i]


        #Combining the different kinds of opacity in each layer
        ########################################################################################################
        _lgr.info('Calculating TOTAL opacity')
        
        #(NWAVE,NG,NLAY)
        TAUTOT = TAUGAS + TAUCIA[:,None,:] + TAUDUST[:,None,:] + TAURAY[:,None,:]
        #print(f'TESTING :: {TAUTOT=}')
        
        if return_grad:
            #(NWAVE,NG,NVMR+2+NDUST,NLAY)
            dTAUTOT = dTAUGAS + dTAUCON[:,None,...]  
        else:
            dTAUTOT = None
        
        self.LayerX.TAUTOT = TAUTOT
        #self.LayerX.dTAUTOT = dTAUTOT
        
        #Calculating the line-of-sight opacities
        #################################################################################################################

        _lgr.info('Calculating TOTAL line-of-sight opacity')
        
        #Calculating the line-of-sight opacities
        TAUTOT_LAYINC = TAUTOT[:,:,self.PathX.LAYINC[:,:]] * self.PathX.SCALE[:,:]  #(NWAVE,NG,NLAYIN,NPATH)
        
        #Calculating the total opacity over the path
        TAUTOT_PATH = np.sum(TAUTOT_LAYINC,2) #(NWAVE,NG,NPATH)
        
        if return_grad:
            dTAUTOT_LAYINC = dTAUTOT[:,:,:,self.PathX.LAYINC[:,:]] * self.PathX.SCALE[:,:] #(NWAVE,NG,NGAS+2+NDUST,NLAYIN,NPATH)
        else:
            dTAUTOT_LAYINC = None
        
        return TAUTOT_LAYINC, TAUTOT_PATH, dTAUTOT_LAYINC

    def calculate_layer_emission(self, return_grad=False):
        #This function calculates the emission radiance per layer along the line-of-sight

        if self.EmissionsX is None:

            EMITOT_LAYINC = None
            dEMITOT_LAYINC = None

        else:

            if return_grad is True:
                raise ValueError("analytical gradients have not yet been introduced with atmospheric emissions")

            #(NWAVE,NGAS+2+NDUST,NLAY)
            EMI = np.zeros((self.SpectroscopyX.NWAVE,self.LayerX.NLAY)) 
            if return_grad is True:
                #(NWAVE,NGAS+2+NDUST,NLAY)
                dEMI = np.zeros((self.SpectroscopyX.NWAVE,self.AtmosphereX.NVMR+2+self.ScatterX.NDUST,self.LayerX.NLAY))

            #Defining the stellar distance
            if( (self.StellarX is not None) & (self.StellarX.SOLEXIST is True) ):  
                dist = self.StellarX.DIST
            else:
                dist = None

            #Calculating the emission rates in [photons cm-2 um-1] or [photons cm-2 (cm-1)-1]
            #(NWAVE,NLAYER,NEM)
            emission_rate = self.EmissionsX.calc_rates_hdf5(self.LayerX.TEMP,dist=dist)

            #Calculating the density of the gases that contribute to the emission and the layer emitted intensity
            for iemi in range(self.EmissionsX.NEM):

                if self.EmissionsX.NGAS[iemi]>1:
                    #the problem is that to get the reaction rate in cm-3 s-1 (as typically included in photochemical models)
                    #we need something that is k*n1*n2, where k is the reaction rate coefficient in cm3 s-1
                    #if we assume k is constant for the layer, then in order to find the integral we need
                    #int(n1*n2*dz). However, here we are doing int(n1*dz)*int(n2*dz), which is not the same.

                    #the solution would be to calculate int(n1*n2*dz) when the layering is performed, but we need
                    #to think how this would be performed
                    raise ValueError("right now we can only deal with emissions that only involve 1 gas")


                for igas in range(self.EmissionsX.NGAS[iemi]):
                    
                    #Finding the index of the gas in the atmosphere
                    igasx = np.where( (self.AtmosphereX.ID==self.EmissionsX.ID[igas,iemi]) & (self.AtmosphereX.ISO==self.EmissionsX.ISO[igas,iemi]) )[0][0]
                    
                    #Calculating the vertical column density in cm-2
                    VLOSDENS = self.LayerX.AMOUNT[:,igasx] * cm2_to_m2   #cm-2

                    #Calculating the emitted radiance from the layer
                    EMI[:,:] += emission_rate[:,:,iemi] * VLOSDENS[np.newaxis,:] / (4.*np.pi) #photons s-1 cm-2 sr-1 um-1

                    if return_grad:
                        #Calculating the gradients
                        dEMI[:,igasx,:] += emission_rate[:,:,iemi] / (4.*np.pi) 


            #Converting from emitted intensity to emitted radiance
            if self.EmissionsX.ISPACE==WaveUnitEnum.Wavenumber_cm:
                factor = (ans.Data.constants.h_planck *ans.Data.constants.c_light_cgs * self.EmissionsX.WAVE)
                EMI *= factor[:,np.newaxis]  #W cm-2 sr-1 (cm-1)-1
                if return_grad:
                    dEMI *= factor[:,np.newaxis,np.newaxis]
            elif self.EmissionsX.ISPACE==WaveUnitEnum.Wavelength_um:
                factor = (ans.Data.constants.h_planck *ans.Data.constants.c_light / (self.EmissionsX.WAVE * 1.0e-6) )
                EMI *= factor[:,np.newaxis]  #W cm-2 sr-1 um-1
                if return_grad:
                    dEMI *= factor[:,np.newaxis,np.newaxis]

            #Calculating the line-of-sight opacities
            #################################################################################################################

            _lgr.info('CIRSradg :: Calculating TOTAL line-of-sight opacity')
            
            #Calculating the line-of-sight opacities
            EMITOT_LAYINC = EMI[:,self.PathX.LAYINC[:,:]] * self.PathX.SCALE[:,:]  #(NWAVE,NLAYIN,NPATH)
            
            if return_grad:
                dEMITOT_LAYINC = dEMI[:,:,self.PathX.LAYINC[:,:]] * self.PathX.SCALE[:,:] #(NWAVE,NGAS+2+NDUST,NLAYIN,NPATH)
            else:
                dEMITOT_LAYINC = None

        return EMITOT_LAYINC,dEMITOT_LAYINC

    def calculate_transmission_spectrum(
            self,
            TAUTOT_PATH,
            dTAUTOT_LAYINC,
            return_grad = False
    ) -> tuple[np.ndarray, None|np.ndarray]:
        SPECOUT = np.exp(-(TAUTOT_PATH))  #(NWAVE,NG,NPATH)
        #del TAUTOT_PATH

        xfac = np.ones(self.SpectroscopyX.NWAVE)
        if self.MeasurementX.IFORM==SpectraUnitEnum.Atmospheric_transmission:  #If IFORM=4 we should multiply the transmission by solar flux
            self.StellarX.calc_solar_flux()
            #Interpolating to the calculation wavelengths
            f =sp.interpolate.interp1d(self.StellarX.WAVE,self.StellarX.SOLFLUX)
            solflux = f(self.SpectroscopyX.WAVE)
            xfac = solflux
            for ipath in range(self.PathX.NPATH):
                for ig in range(self.SpectroscopyX.NG):
                    SPECOUT[:,ig,ipath] = SPECOUT[:,ig,ipath] * xfac


        if return_grad:
            dSPECOUT = np.transpose(-SPECOUT * np.transpose(dTAUTOT_LAYINC,axes=[2,3,0,1,4]),axes=[2,3,0,1,4])
        else:
            dSPECOUT = None
        return SPECOUT, dSPECOUT

    def calculate_absorption_spectrum(
            TAUTOT_PATH,
            return_grad = False
    ) -> tuple[np.ndarray]:
        SPECOUT = 1.0 - np.exp(-(TAUTOT_PATH)) #(NWAVE,NG,NPATH)
        return SPECOUT, None
    
    def calculate_thermal_emission_spectrum(
            self,
            TAUTOT_LAYINC,
            dTAUTOT_LAYINC,
            EMITOT_LAYINC,
            dEMITOT_LAYINC,
            return_grad = False
    ) -> tuple[np.ndarray, None|np.ndarray, None|np.ndarray]:
        
        _lgr.info('CIRSradg :: Calculating THERMAL_EMISSION')
        
        SPECOUT = np.zeros([self.SpectroscopyX.NWAVE,self.SpectroscopyX.NG,self.PathX.NPATH])
        if return_grad:
            dSPECOUT = np.zeros([self.SpectroscopyX.NWAVE,self.SpectroscopyX.NG,dTAUTOT_LAYINC.shape[2],self.PathX.NLAYIN.max(),self.PathX.NPATH])
            dTSURF = np.zeros((self.SpectroscopyX.NWAVE,self.SpectroscopyX.NG,self.PathX.NPATH))
        else:
            dSPECOUT = None
            dTSURF = None
        
        #Defining the units of the output spectrum
        xfac = np.ones(self.SpectroscopyX.NWAVE)
        if self.MeasurementX.IFORM==SpectraUnitEnum.FluxRatio:
            xfac*=np.pi*4.*np.pi*((self.AtmosphereX.RADIUS)*1.0e2)**2.
            
            #Calculating the solar flux
            self.StellarX.calc_solar_flux()
            
            #Interpolating to the calculation wavelengths
            f = scipy.interpolate.interp1d(self.StellarX.WAVE,self.StellarX.SOLFLUX)
            solflux = f(self.SpectroscopyX.WAVE)  #stellar flux spectrum (W cm-2 um-1 or W cm-2 (cm-1)-1)
            xfac = xfac / solflux

        #Interpolating the emitted radiance in each layer to the Spectroscopy units
        if((self.EmissionsX is not None)):
            if((self.EmissionsX.NEM>0)):

                if self.EmissionsX.ISPACE != self.MeasurementX.ISPACE:
                    raise ValueError("error :: ISPACE must be the same in Emissions and Measurement")
            
                f_emit = scipy.interpolate.interp1d(self.EmissionsX.WAVE,EMITOT_LAYINC,axis=0,bounds_error=False,fill_value=0.0)
                EMITOT_LAYINC = f_emit(self.SpectroscopyX.WAVE)

                if return_grad:
                    f_demit = scipy.interpolate.interp1d(self.EmissionsX.WAVE,dEMITOT_LAYINC,axis=0,bounds_error=False,fill_value=0.0)
                    dEMITOT_LAYINC = f_demit(self.SpectroscopyX.WAVE)

        #Interpolating the emissivity of the self.SurfaceX to the calculation wavelengths
        if self.SurfaceX.TSURF>0.0:
            f = scipy.interpolate.interp1d(self.SurfaceX.VEM,self.SurfaceX.EMISSIVITY)
            EMISSIVITY = f(self.SpectroscopyX.WAVE)
        else:
            EMISSIVITY = np.zeros(self.SpectroscopyX.NWAVE)
        
        #Calculating the contribution from surface reflectance
        if( 
            (self.StellarX.SOLEXIST is True) 
            and (self.SurfaceX.GASGIANT is False) 
            and (self.SurfaceX.LOWBC != LowerBoundaryConditionEnum.THERMAL) ):
            
            #Calculating solar flux at top of the atmosphere
            self.StellarX.calc_solar_flux()
            f = scipy.interpolate.interp1d(self.StellarX.WAVE,self.StellarX.SOLFLUX)
            SOLFLUX = f(self.SpectroscopyX.WAVE)
            
            #Calculating the surface reflectance
            if self.SurfaceX.LOWBC == LowerBoundaryConditionEnum.LAMBERTIAN: #Lambertian reflection
                
                ALBEDO = np.zeros(self.SpectroscopyX.NWAVE)
                ALBEDO[:] = 1.0 - EMISSIVITY[:] if self.SurfaceX.GALB < 0.0 else self.SurfaceX.GALB
                
                REFLECTANCE = np.zeros(self.SpectroscopyX.NWAVE)
                #REFLECTANCE[:] = self.SurfaceX.calc_Lambert_BRDF(ALBEDO,self.ScatterX.SOL_ANG)[:,0]
            
        else:
            SOLFLUX = np.zeros(self.SpectroscopyX.NWAVE)
            REFLECTANCE = np.zeros(self.SpectroscopyX.NWAVE)
        
        #Calculating the spectra
        for ipath in range(self.PathX.NPATH):
            NLAYIN = self.PathX.NLAYIN[ipath]
            EMTEMP = self.PathX.EMTEMP[0:NLAYIN,ipath]
            EMPRESS = self.LayerX.PRESS[self.PathX.LAYINC[0:NLAYIN,ipath]]

            if return_grad:

                if EMITOT_LAYINC is not None:
                    EMRAD = EMITOT_LAYINC[:,0:NLAYIN,ipath]
                else:
                    EMRAD = None

                #if dEMITOT_LAYINC is not None:
                #    dEMRAD = dEMITOT_LAYINC[:,:,0:NLAYIN,ipath]
                #else:
                #    dEMRAD = None

                SPECOUT[:,:,ipath],dSPECOUT[:,:,:,0:NLAYIN,ipath],dTSURF[:,:,ipath] = calc_thermal_emission_spectrumg(self.MeasurementX.ISPACE,self.SpectroscopyX.WAVE,TAUTOT_LAYINC[:,:,0:NLAYIN,ipath],dTAUTOT_LAYINC[:,:,:,0:NLAYIN,ipath],self.AtmosphereX.NVMR,EMTEMP,EMPRESS,self.SurfaceX.TSURF,EMISSIVITY)
            else:

                if EMITOT_LAYINC is not None:
                    EMRAD = EMITOT_LAYINC[:,0:NLAYIN,ipath]
                else:
                    EMRAD = None

                SPECOUT[:,:,ipath] = calc_thermal_emission_spectrum(self.MeasurementX.ISPACE,self.SpectroscopyX.WAVE,TAUTOT_LAYINC[:,:,0:NLAYIN,ipath],EMRAD,EMTEMP,EMPRESS,self.SurfaceX.TSURF,EMISSIVITY,SOLFLUX,REFLECTANCE,self.PathX.SOL_ANG[ipath],self.PathX.EMISS_ANG[ipath])
            
            #Changing the units of the spectra and gradients
            SPECOUT[:,:,ipath] = (SPECOUT[:,:,ipath].T * xfac).T
            if return_grad:
                dTSURF[:,:,ipath] = (dTSURF[:,:,ipath].T * xfac).T
                dSPECOUT[:,:,:,:,ipath] = np.transpose(np.transpose(dSPECOUT[:,:,:,:,ipath],axes=[1,2,3,0])*xfac,axes=[3,0,1,2])
        
        return SPECOUT, dSPECOUT, dTSURF

    def calculate_single_scattering_plane_parallel_spectrum(
            self,
            TAUTOT_LAYINC,
            return_grad = False
    ) -> np.ndarray:

        _lgr.info('CIRSrad :: Performing single scattering calculation')
 
        #Obtaining the phase function of each aerosol at the scattering angle if single scattering
        sol_ang = self.PathX.SOL_ANG     #(NPATH)
        emiss_ang = self.PathX.EMISS_ANG #(NPATH)
        azi_ang = self.PathX.AZI_ANG     #(NPATH)

        #Calculating cos(alpha), where alpha is the scattering angle 
        calpha = np.sin(sol_ang / 180. * np.pi) * np.sin(emiss_ang / 180. * np.pi) * np.cos( azi_ang/180.*np.pi - np.pi ) - \
                np.cos(emiss_ang / 180. * np.pi) * np.cos(sol_ang / 180. * np.pi)
                
        #Calculating the phase function for each aerosol type
        phase_function = np.zeros((self.SpectroscopyX.NWAVE,self.PathX.NPATH,self.ScatterX.NDUST+1))
        phase_function[:,:,0:self.ScatterX.NDUST] = self.ScatterX.calc_phase(np.arccos(calpha)/np.pi*180.,self.SpectroscopyX.WAVE)  
        phase_function[:,:,self.ScatterX.NDUST] = self.ScatterX.calc_phase_ray(np.arccos(calpha)/np.pi*180.)
        phase_function = np.transpose(phase_function,(0,2,1)) #(NWAVE,NDUST+1,NPATH) 

        # Single scattering albedo
        omega = np.zeros((self.SpectroscopyX.NWAVE, self.SpectroscopyX.NG, self.LayerX.NLAY))
        iin = np.where(self.LayerX.TAUTOT > 0.0)
        if iin[0].size > 0:
            omega[iin[0], iin[1], iin[2]] = (
                (self.LayerX.TAURAY[iin[0], iin[2]] + self.LayerX.TAUSCAT[iin[0], iin[2]]) /
                self.LayerX.TAUTOT[iin[0], iin[1], iin[2]]
                )

        #Solar flux at the top of the atmosphere
        if self.StellarX.SOLEXIST is True:  
            self.StellarX.calc_solar_flux()
            solar = np.interp(self.SpectroscopyX.WAVE,self.StellarX.WAVE,self.StellarX.SOLFLUX)
        else:
            solar = np.zeros(self.SpectroscopyX.NWAVE)

        #Defining the units of the output spectrum
        xfac = np.ones(self.SpectroscopyX.NWAVE)
        if self.MeasurementX.IFORM==SpectraUnitEnum.FluxRatio:
            xfac *= np.pi*4.*np.pi*((self.AtmosphereX.RADIUS)*1.0e2)**2.
            f = scipy.interpolate.interp1d(self.StellarX.VCONV,self.StellarX.SOLSPEC)
            solpspec = f(self.SpectroscopyX.WAVE)  #Stellar power spectrum (W (cm-1)-1 or W um-1)
            xfac = xfac / solpspec

        #Surface emissivity
        if self.SurfaceX.TSURF>0.0:
            f = scipy.interpolate.interp1d(self.SurfaceX.VEM,self.SurfaceX.EMISSIVITY)
            EMISSIVITY = f(self.SpectroscopyX.WAVE)
        else:
            EMISSIVITY = np.zeros(self.SpectroscopyX.NWAVE)
            
        #Surface reflectance
        if self.SurfaceX.LOWBC != LowerBoundaryConditionEnum.THERMAL:
            BRDF = self.SurfaceX.calc_BRDF(self.SpectroscopyX.WAVE,self.PathX.SOL_ANG,self.PathX.EMISS_ANG,self.PathX.AZI_ANG) #(NWAVE,NPATH)
        else:
            BRDF = np.zeros((self.SpectroscopyX.NWAVE,self.PathX.NPATH))

        #Looping over path
        SPECOUT = np.zeros((self.SpectroscopyX.NWAVE,self.SpectroscopyX.NG,self.PathX.NPATH))
        for ipath in range(self.PathX.NPATH):
                            
            #Average phsae function for each layer
            phasex = np.zeros((self.SpectroscopyX.NWAVE,self.ScatterX.NDUST+1,self.LayerX.NLAY))
            
            phasex[:,0:self.ScatterX.NDUST,:] = np.transpose((phase_function[:,0:self.ScatterX.NDUST,ipath] * np.transpose(self.LayerX.TAUCLSCAT[:,:,:],axes=(1,0,2))),axes=(1,2,0))
            phasex[:,self.ScatterX.NDUST,:] = np.transpose(phase_function[:,self.ScatterX.NDUST,ipath] * np.transpose(self.LayerX.TAURAY[:,:]))
            phase = np.sum(phasex,axis=1) #(NWAVE,NLAY)
            tau_scat = self.LayerX.TAURAY + self.LayerX.TAUSCAT
            mask = tau_scat > 0
            phase[mask] = phase[mask] / tau_scat[mask]
            #Selecting properties across the path
            NLAYIN = self.PathX.NLAYIN[ipath]
            EMTEMP = self.PathX.EMTEMP[0:NLAYIN,ipath]
            EMPHASE = phase[:,self.PathX.LAYINC[0:NLAYIN,ipath]]
            EMOMEGA = omega[:,:,self.PathX.LAYINC[0:NLAYIN,ipath]]

            #Calculating the spectrum
            SPECOUT[:,:,ipath] = calc_singlescatt_plane_spectrum(
                self.MeasurementX.ISPACE, self.SpectroscopyX.WAVE,
                self.LayerX.TAUTOT[:,:,self.PathX.LAYINC[0:NLAYIN,ipath]], # Passed Vertical Depth
                EMTEMP, EMOMEGA, EMPHASE, self.SurfaceX.TSURF,
                EMISSIVITY, BRDF[:,ipath], solar, sol_ang[ipath], emiss_ang[ipath]
            )
    
            #Changing the units of the spectra
            SPECOUT[:,:,ipath] = (SPECOUT[:,:,ipath].T * xfac).T
        
        return SPECOUT

    def calculate_downward_multiple_scattering_spectrum(
            self,
            return_grad = False
    ) -> np.ndarray:
        raise NotImplementedError('Downwards flux calculation at the bottom of the atmosphere is not implemented')

    def calculate_multiple_scattering_spectrum(
            self,
            return_grad = False,
            dTAUTOT_LAYINC = None,
    )->np.ndarray | tuple[np.ndarray,np.ndarray,np.ndarray]:
        """
            Spectrum with the multiple scattering (adding-doubling) calculation

            If return_grad, also returns the gradients with respect to the layer properties in the same form as
            calculate_thermal_emission_spectrum, from the derivatives calculated in reverse mode (scloud11wave_adjoint):
            dSPECOUT(NWAVE,NG,NVMR+2+NDUST,NLAYIN,NPATH) and dTSURF(NWAVE,NG,NPATH). dTAUTOT_LAYINC are the derivatives of
            the line-of-sight opacities from calculate_layer_opacity.
        """
        _lgr.info('CIRSrad :: Performing multiple scattering calculation')
        _lgr.info(f"CIRSrad :: NF =  {(self.ScatterX.NF,'; NMU = ',self.ScatterX.NMU,'; NPHI = ',self.ScatterX.NPHI)}")
        _lgr.debug(f'{self.PathX.EMISS_ANG=} {self.PathX.SOL_ANG=} {self.PathX.AZI_ANG=}')


        #Calculating the solar flux at the top of the atmosphere
        solar = np.zeros(self.SpectroscopyX.NWAVE)
        if self.StellarX.SOLEXIST==True:
            self.StellarX.calc_solar_flux()
            f = scipy.interpolate.interp1d(self.StellarX.WAVE,self.StellarX.SOLFLUX)
            solar[:] = f(self.SpectroscopyX.WAVE)  #W cm-2 (cm-1)-1 or W cm-2 um-1 

        #Defining the units of the output spectrum
        xfac = 1.
        if self.MeasurementX.IFORM==SpectraUnitEnum.FluxRatio:
            xfac=np.pi*4.*np.pi*((self.AtmosphereX.RADIUS)*1.0e2)**2.
            f = scipy.interpolate.interp1d(self.StellarX.WAVE,self.StellarX.SOLSPEC)
            solpspec = f(self.SpectroscopyX.WAVE)  #Stellar power spectrum (W (cm-1)-1 or W um-1)
            xfac = xfac / solpspec
        elif self.MeasurementX.IFORM==SpectraUnitEnum.Integrated_spectral_power:
            xfac=np.pi*4.*np.pi*((self.AtmosphereX.RADIUS)*1.0e2)**2. 
        
        #Calculating the radiance
        if return_grad:
            return self.scloud11waveg(self.SpectroscopyX.WAVE,self.ScatterX,self.SurfaceX,self.LayerX,self.MeasurementX,self.PathX,solar,dTAUTOT_LAYINC)

        SPECOUT = self.scloud11wave(self.SpectroscopyX.WAVE,self.ScatterX,self.SurfaceX,self.LayerX,self.MeasurementX,self.PathX, solar)
        
        return SPECOUT

    ################################################################################################

    def CIRSrad(
            self, 
            return_grad=False, 
            include_tau_gas=True,
            include_tau_dust=True,
            include_tau_cia=True
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:

        """
            FUNCTION NAME : CIRSrad()

            DESCRIPTION : This function computes the spectrum given the calculation type

            INPUTS :

            OPTIONAL INPUTS: 
            
                return_grad : bool
                    If True, will calculate and return gradients otherwise will not.

                include_tau_gas : bool
                    If False, it will not add any opacity contributions by gases
                
                include_tau_dust : bool
                    If False, it will not add any opacity contributions by aerosols

                include_tau_cia : bool
                    If False, it will not add any opacity contributions from CIA

            OUTPUTS :

                SPECOUT(Spectroscopy.NWAVE,Path.NPATH) :: Output spectrum (non-convolved) in the units given by IMOD
                [optional] dSPECOUT(self.SpectroscopyX.NWAVE,self.SpectroscopyX.NG,self.AtmosphereX.NVMR+2+self.ScatterX.NDUST,self.PathX.NLAYIN.max(),self.PathX.NPATH) :: gradient of output spectrum
                [optional] dTSURF(self.SpectroscopyX.NWAVE,self.SpectroscopyX.NG,self.PathX.NPATH) :: gradient of surface temperature
            
            
            CALLING SEQUENCE:

                SPECOUT = self.CIRSrad(
                    include_tau_gas=True,
                    include_tau_dust=True,
                    include_tau_cia=True
                )
                
                SPECOUT, dSPECOUT, dTSURF = self.CIRSrad(
                    include_tau_gas=True,
                    include_tau_dust=True,
                    include_tau_cia=True,
                    return_grad=True
                )
    

            MODIFICATION HISTORY : Juan Alday (25/07/2021)

        """
        
        #Initialise some arrays
        ###################################

        #Calculating the line-of-sight opacity of each layer
        ######################################################
        (
            TAUTOT_LAYINC, 
            TAUTOT_PATH, 
            dTAUTOT_LAYINC,
        ) = self.calculate_layer_opacity(
            return_grad,
            include_tau_gas=include_tau_gas,
            include_tau_cia=include_tau_cia,
            include_tau_dust=include_tau_dust
        )

        #TAUTOT_LAYINC is the line-of-sight opacity in each layer and path (NWAVE,NG,NLAYIN,NPATH)
        #TAUTOT_PATH is the line-of-sight opacity integrated across all layers (NWAVE,NG,NPATH)
        #dTAUTOT_LAYINC are the derivatives of the line-of-sight opacity in each layer and path for each atmospheric parameter

        #Derivatives that do not go through the layer properties mapped by map2pro (layer pressure, layer thickness,
        #aerosol cross sections) are carried as extra rows of dTAUTOT_LAYINC (see append_gradient_rows)
        NPAR = self.AtmosphereX.NVMR+2+self.ScatterX.NDUST
        dTAUTOT_LAYINC = self.append_gradient_rows(dTAUTOT_LAYINC, return_grad, include_tau_gas, include_tau_cia)

        #Calculating the line-of-sight emission of each layer (non thermal emission)
        ############################################################################

        (
            EMITOT_LAYINC,
            dEMITOT_LAYINC,
        ) = self.calculate_layer_emission(return_grad)


        
        #Step through the different number of paths and calculate output spectrum
        ############################################################################

        #Output paths may be:
        #	      Imod
        #		0	(Atm) Pure transmission
        #		1	(Atm) Absorption (useful for small transmissions)
        #		2	(Atm) Emission. Planck function evaluated at each
        #				wavenumber. NOT SUPPORTED HERE.
        #		3	(Atm) Emission. Planck function evaluated at bin
        #				center.
        #		8	(Combined Cell,Atm) The product of two
        #				previous output paths.
        #		11	(Atm) Contribution function.
        #		13	(Atm) SCR Sideband
        #		14	(Atm) SCR Wideband
        #		15	(Atm) Multiple scattering (multiple models)
        #		16	(Atm) Single scattering approximation.
        #		21	(Atm) Net flux calculation (thermal)
        #		22	(Atm) Limb scattering calculation
        #		23	(Atm) Limb scattering calculation using precomputed
        #			      internal radiation field.
        #		24	(Atm) Net flux calculation (scattering)
        #		25	(Atm) Upwards flux (internal) calculation (scattering)
        #		26	(Atm) Upwards flux (top) calculation (scattering)
        #		27	(Atm) Downwards flux (bottom) calculation (scattering)
        #		28	(Atm) Single scattering approximation (spherical)

        IMODM  = np.unique(self.PathX.IMOD)
        assert IMODM.size==1, 'CIRSrad :: IMODM should be a single value, multiple path calculation types not supported yet'

        IMODM = PathCalcEnum(IMODM[0])  #Convert to enum
        
        _lgr.info(f'CIRSrad :: IMODM = {IMODM!r}')
        
        SPECOUT = np.zeros([self.SpectroscopyX.NWAVE,self.SpectroscopyX.NG,self.PathX.NPATH])
        if return_grad:
            dSPECOUT = np.zeros([self.SpectroscopyX.NWAVE,self.SpectroscopyX.NG,dTAUTOT_LAYINC.shape[2],self.PathX.NLAYIN.max(),self.PathX.NPATH])
            dTSURF = np.zeros((self.SpectroscopyX.NWAVE,self.SpectroscopyX.NG,self.PathX.NPATH))
        else:
            dSPECOUT = None
            dTSURF = None
        
        if not (PathCalcEnum.ABSORBTION 
                | PathCalcEnum.THERMAL_EMISSION 
                | PathCalcEnum.MULTIPLE_SCATTERING
                | PathCalcEnum.SINGLE_SCATTERING_PLANE_PARALLEL
            ) & IMODM:  #Pure transmission
            SPECOUT, dSPECOUT = self.calculate_transmission_spectrum(TAUTOT_PATH, dTAUTOT_LAYINC, return_grad)
        
        elif PathCalcEnum.ABSORBTION in IMODM: #Absorbtion (useful for small transmissions) 
            SPECOUT, dSPECOUT = self.calculate_absorption_spectrum(TAUTOT_PATH, return_grad)
        
        elif PathCalcEnum.THERMAL_EMISSION in IMODM: #Thermal emission from planet 
            SPECOUT, dSPECOUT, dTSURF = self.calculate_thermal_emission_spectrum(TAUTOT_LAYINC, dTAUTOT_LAYINC, EMITOT_LAYINC, dEMITOT_LAYINC, return_grad)
        
        elif PathCalcEnum.SINGLE_SCATTERING_PLANE_PARALLEL in IMODM: #Single scattering calculation
            if return_grad:
                raise NotImplementedError('error in CIRSrad :: analytical gradients not available for single scattering calculations')
            SPECOUT = self.calculate_single_scattering_plane_parallel_spectrum(TAUTOT_LAYINC, return_grad)
        
        elif (PathCalcEnum.DOWNWARD_FLUX | PathCalcEnum.MULTIPLE_SCATTERING) in IMODM: #Downwards flux (bottom) calculation (scattering)
            if return_grad:
                raise NotImplementedError('error in CIRSrad :: analytical gradients not available for downward flux calculations')
            SPECOUT = self.calculate_downward_multiple_scattering_spectrum(return_grad)
        
        elif PathCalcEnum.MULTIPLE_SCATTERING in IMODM: #Multiple scattering calculation
            if return_grad:
                SPECOUT, dSPECOUT, dTSURF = self.calculate_multiple_scattering_spectrum(return_grad, dTAUTOT_LAYINC)
            else:
                SPECOUT = self.calculate_multiple_scattering_spectrum(return_grad)
        
        else:
            raise NotImplementedError(f'error in CIRSrad :: Calculation type "{IMODM}" not included in CIRSrad')


        # Convert spectral radiance and its gradients to I/F.
        if self.MeasurementX.IFORM == SpectraUnitEnum.I_over_F:
            self.StellarX.calc_solar_flux()
            interpolate_solar_flux = scipy.interpolate.interp1d(
                self.StellarX.WAVE, self.StellarX.SOLFLUX
            )
            solar_flux = interpolate_solar_flux(self.SpectroscopyX.WAVE)
            radiance_to_iof = np.pi / solar_flux

            # (NWAVE, 1, 1) broadcasts over g-ordinates and paths.
            SPECOUT *= radiance_to_iof[:, None, None]

            if return_grad:
                dTSURF *= radiance_to_iof[:, None, None]
                dSPECOUT *= radiance_to_iof[:, None, None, None, None]

        #Now integrate over g-ordinates
        SPECOUT = np.tensordot(SPECOUT, self.SpectroscopyX.DELG, axes=([1],[0])) #NWAVE,NPATH

        if return_grad:
            dSPECOUT = np.nan_to_num(np.tensordot(dSPECOUT, self.SpectroscopyX.DELG, axes=([1],[0]))) #(WAVE,NGAS+2+NDUST,NLAYIN,NPATH)
            dTSURF = np.tensordot(dTSURF, self.SpectroscopyX.DELG, axes=([1],[0])) #NWAVE,NPATH
            if self.extra_rows['delh'] is not None:
                self.dSPEC_DELH = dSPECOUT[:,self.extra_rows['delh'],:,:]
            if self.extra_rows['press'] is not None:
                self.dSPEC_PRESS = dSPECOUT[:,self.extra_rows['press'],:,:]
            if len(self.extra_rows['pops']) > 0:
                #Summed over the layers: the cross sections are the same in all layers
                self.dSPEC_KEXT = dSPECOUT[:,self.extra_rows['kext'],:,:].sum(axis=2)    #(NWAVE,NPOP,NPATH)
                self.dSPEC_KSCA = dSPECOUT[:,self.extra_rows['ksca'],:,:].sum(axis=2)
            dSPECOUT = dSPECOUT[:,0:NPAR,:,:]
            return SPECOUT, dSPECOUT, dTSURF
        else:
            return SPECOUT


    ###############################################################################################

    def calc_tau_cia(self,ISPACE=None,WAVEC=None,CIA=None,Atmosphere=None,Layer=None,MakePlot=False):
        """
            Calculate the CIA opacity in each atmospheric layer
            This is the new version developed for archNEMESIS (more versatile in terms of CIA pairs included)
            
            @param ISPACE: int
                Flag indicating whether the calculation must be performed in wavenumbers (0) or wavelength (1)
            @param WAVEC: int
                Wavenumber (cm-1) or wavelength array (um)
            @param CIA: class
                Python class defining the CIA cross sections
            @param Atmosphere: class
                Python class defining the reference atmosphere
            @param Layer: class
                Layer :: Python class defining the layering scheme to be applied in the calculations

            Outputs
            ________

            TAUCIA(NWAVE,NLAY) :: CIA optical depth in each atmospheric layer
            dTAUCIA(NWAVE,NLAY,NVMR+2) :: Rate of change of CIA optical depth with:
                                 (0 to NVMR-1) Gaseous VMRs
                                 (NVMR) Temperature
                                 (NVMR+1) para-H2 fraction
        """

        #from scipy import interpolate
        from archnemesis.CIA_0 import co2cia,n2h2cia,n2n2cia

       #Initialising variables
        if ISPACE is None:
            ISPACE = WaveUnitEnum(self.MeasurementX.ISPACE)
        if WAVEC is None:
            WAVEC = self.SpectroscopyX.WAVE
        if CIA is None:
            CIA = self.CIAX
        if Atmosphere is None:
            Atmosphere = self.AtmosphereX
        if Layer is None:
            Layer = self.LayerX
            
        #Calculating the volume mixing ratios of each species in each layer
        q = np.transpose(Layer.PP.T / Layer.PRESS) #(NLAY,NVMR)
        
        #Calculating index of the species with additional continua (CO2-CO2, N2-N2, N2-H2); the pairs in the
        #CIA table (including those of He and CH4) are found from CIA.IPAIRG1/IPAIRG2 below
        ico2 = -1
        ih2 = -1
        in2 = -1
        for i in range(Atmosphere.NVMR):

            if Atmosphere.ID[i]==ans.enum.GasEnum.H2:
                if((Atmosphere.ISO[i]==0) or (Atmosphere.ISO[i]==1)):
                    ih2 = i

            if Atmosphere.ID[i]==ans.enum.GasEnum.N2:
                in2 = i

            if Atmosphere.ID[i]==ans.enum.GasEnum.CO2:
                if((Atmosphere.ISO[i]==0) or (Atmosphere.ISO[i]==1)):
                    ico2 = i
        
        #Calculating which pairs depend on the ortho/para-H2 ratio
        INORMALD = CIA.locate_INORMAL_pairs()
        
        #Calculating the factor to be multiplied by the cross sections to get total optical depth
        TOTAM = Layer.TOTAM * cm2_to_m2 #Total column density in each layer (cm-2)
        XLEN = Layer.DELH * 1.0e2 #Height of each layer (cm)
        XFAC = TOTAM**2. / XLEN   #molec^2 cm-5, which multiplied by cross sections in cm5 molec-2 gives unitless optical depth
        
        #Defining the calculation wavenumbers
        if ISPACE==WaveUnitEnum.Wavenumber_cm:
            WAVEN = WAVEC
        elif ISPACE==WaveUnitEnum.Wavelength_um:
            WAVEN = 1.e4/WAVEC
            isort = np.argsort(WAVEN)
            WAVEN = WAVEN[isort]

        if((WAVEN.min()<CIA.WAVEN.min()) or (WAVEN.max()>CIA.WAVEN.max())):
            _lgr.warning(' in CIA :: Calculation wavelengths expand a larger range than in CIA table')
            
       #calculating the CIA opacity at the correct temperature and wavenumber
        NWAVEC = len(WAVEC)   #Number of calculation wavelengths
        tau_cia_layer = np.zeros((NWAVEC,Layer.NLAY))
        dtau_cia_layer = np.zeros((NWAVEC,Layer.NLAY,Atmosphere.NVMR+2)) #gradients are calculated wrt each of the gas vmrs, temperature and para-H2 fraction
        for ilay in range(Layer.NLAY):

            #Interpolating to the correct temperature
            temp1 = Layer.TEMP[ilay]
            it = np.argmin(np.abs(CIA.TEMP-temp1))
            #temp0 = CIA.TEMP[it]
            tclamped = False   #Temperature outside the table (set to the edge, so the opacity does not depend on it)

            if CIA.TEMP[it]>=temp1:
                ithi = it
                if it==0:
                    tclamped = temp1 < CIA.TEMP[it]
                    temp1 = CIA.TEMP[it]
                    itl = 0
                    ithi = 1
                else:
                    itl = it - 1

            elif CIA.TEMP[it]<temp1:
                itl = it
                if it==CIA.NT-1:
                    tclamped = True
                    temp1 = CIA.TEMP[it]
                    ithi = CIA.NT - 1
                    itl = CIA.NT - 2
                else:
                    ithi = it + 1
            
            frac1 = Layer.FRAC[ilay]
            ip = np.argmin(np.abs(CIA.FRAC-frac1))
            #frac0 = CIA.FRAC[ip]
            
            if CIA.FRAC[ip]>=frac1:
                iphi = ip
                if ip==0:
                    frac1 = CIA.FRAC[ip]
                    ipl = 0
                    iphi = 1
                else:
                    ipl = ip - 1

            elif CIA.FRAC[ip]<frac1:
                ipl = ip
                if ip==CIA.NPARA-1:
                    temp1 = CIA.FRAC[ip]
                    iphi = CIA.NPARA - 1
                    ipl = CIA.NPARA - 2
                else:
                    iphi = ip + 1
            
            if CIA.NPARA == 0:
                ipl = 0
                iphi = 0
                
            # Extracting the CIA coefficients for the 4 surrounding points
            ktloplo = CIA.K_CIA[:, ipl, itl, :]
            kthiplo = CIA.K_CIA[:, ipl, ithi, :]
            ktlophi = CIA.K_CIA[:, iphi, itl, :]
            kthiphi = CIA.K_CIA[:, iphi, ithi, :]

            # Interpolation factors for temperature
            fhl_temp = (temp1 - CIA.TEMP[itl]) / (CIA.TEMP[ithi] - CIA.TEMP[itl])
            fhh_temp = (CIA.TEMP[ithi] - temp1) / (CIA.TEMP[ithi] - CIA.TEMP[itl])
            dfhldT = 0.0 if tclamped else 1.0 / (CIA.TEMP[ithi] - CIA.TEMP[itl])
            #dfhhdT = -1.0 / (CIA.TEMP[ithi] - CIA.TEMP[itl])

            # Interpolation factors for para fraction
            if len(CIA.FRAC) > 1:
                fhl_frac = (frac1 - CIA.FRAC[ipl]) / (CIA.FRAC[iphi] - CIA.FRAC[ipl])
                fhh_frac = (CIA.FRAC[iphi] - frac1) / (CIA.FRAC[iphi] - CIA.FRAC[ipl])
                #dfhldF = 1.0 / (CIA.FRAC[iphi] - CIA.FRAC[ipl])
                #dfhhdF = -1.0 / (CIA.FRAC[iphi] - CIA.FRAC[ipl])
            else:
                fhl_frac = 0.5
                fhh_frac = 0.5
                #dfhldF = 0.0
                #dfhhdF = 0.0

            # Final interpolation for kt and dktdT considering both temperature and para fraction
            ktlo = ktloplo * fhh_temp + kthiplo * fhl_temp
            kthi = ktlophi * fhh_temp + kthiphi * fhl_temp

            kt = ktlo * fhh_frac + kthi * fhl_frac
            # Derivative with respect to temperature
            dktdT = ((kthiplo - ktloplo) * fhh_frac + (kthiphi - ktlophi) * fhl_frac) * dfhldT

            # Derivative with respect to fraction
            #dktdF = (kthi - ktlo) * dfhldF + (ktlophi - ktloplo) * dfhhdF
                        
            #Only the calculation wavenumbers covered by the CIA table get a contribution (zero outside)
            sum1 = np.zeros(NWAVEC)  #Temporary array to store the contribution from all CIA pairs
            inwave1 = np.where( (WAVEN>=CIA.WAVEN.min()) & (WAVEN<=CIA.WAVEN.max()) )[0]
            if len(inwave1)>0:

                for ipair in range(CIA.NPAIR):
                    
                    #Getting the indices of the two gases in the CIA pair
                    igas1 = np.where( Atmosphere.ID==CIA.IPAIRG1[ipair] )[0]
                    igas2 = np.where( Atmosphere.ID==CIA.IPAIRG2[ipair] )[0]
                    
                    if len(igas1)>1:
                        #raise ValueError('error in calc_tau_cia :: CIA does not currently allow the calculation of the CIA contribution from different isotopes.')
                        igas1 = np.where( (Atmosphere.ID==CIA.IPAIRG1[ipair]) & (Atmosphere.ISO==1) )[0] #Selecting the most abundant isotope only
                
                    if len(igas2)>1:
                        #raise ValueError('error in calc_tau_cia :: CIA does not currently allow the calculation of the CIA contribution from different isotopes.')
                        igas2 = np.where( (Atmosphere.ID==CIA.IPAIRG2[ipair]) & (Atmosphere.ISO==1) )[0] #Selecting the most abundant isotope only
                
                    
                    if((len(igas1)==1) & (len(igas2)==1)):
                        
                        #Both gases are defined in the atmosphere and therefore we can have CIA absorption
                        igas1 = igas1[0]
                        igas2 = igas2[0]
                        
                        
                        #Interpolating the CIA cross sections to the correct wavenumbers
                        k_cia = np.zeros(NWAVEC)
                        dkdT_cia = np.zeros(NWAVEC)
                        
                        f =sp.interpolate.interp1d(CIA.WAVEN,kt[ipair,:])
                        k_cia[inwave1] = f(WAVEN[inwave1])
                        f =sp.interpolate.interp1d(CIA.WAVEN,dktdT[ipair,:])
                        dkdT_cia[inwave1] = f(WAVEN[inwave1])
                
                        if INORMALD[ipair]==True:
                            #This pair depends on the INORMAL flag and is used only if the flag is true
                        
                            if CIA.INORMALT[ipair]==CIA.INORMAL:
                            
                                sum1[:] = sum1[:] + k_cia[:] * q[ilay,igas1] * q[ilay,igas2]
                                
                                dtau_cia_layer[:,ilay,igas1] = dtau_cia_layer[:,ilay,igas1] + q[ilay,igas2] * k_cia[:]
                                dtau_cia_layer[:,ilay,igas2] = dtau_cia_layer[:,ilay,igas2] + q[ilay,igas1] * k_cia[:]
                                dtau_cia_layer[:,ilay,Atmosphere.NVMR] = dtau_cia_layer[:,ilay,Atmosphere.NVMR] + dkdT_cia[:] * q[ilay,igas1] * q[ilay,igas2]
                                
                        else:
                            
                            #This pair does not depend in the INORMAL flag
                            sum1[:] = sum1[:] + k_cia[:] * q[ilay,igas1] * q[ilay,igas2]
                            
                            dtau_cia_layer[:,ilay,igas1] = dtau_cia_layer[:,ilay,igas1] + q[ilay,igas2] * k_cia[:]
                            dtau_cia_layer[:,ilay,igas2] = dtau_cia_layer[:,ilay,igas2] + q[ilay,igas1] * k_cia[:]
                            dtau_cia_layer[:,ilay,Atmosphere.NVMR] = dtau_cia_layer[:,ilay,Atmosphere.NVMR] + dkdT_cia[:] * q[ilay,igas1] * q[ilay,igas2]
                            
            #Look up CO2-CO2 CIA coefficients (external)
            if ico2!=-1:
                k_co2 = co2cia(WAVEN)
                sum1[:] = sum1[:] + k_co2[:] * q[ilay,ico2] * q[ilay,ico2]
                dtau_cia_layer[:,ilay,ico2] = dtau_cia_layer[:,ilay,ico2] + 2.*q[ilay,ico2]*k_co2[:]

            #Look up N2-N2 NIR CIA coefficients (external)
            if in2!=-1:
                k_n2n2 = n2n2cia(WAVEN)
                sum1[:] = sum1[:] + k_n2n2[:] * q[ilay,in2] * q[ilay,in2]
                dtau_cia_layer[:,ilay,in2] = dtau_cia_layer[:,ilay,in2] + 2.*q[ilay,in2]*k_n2n2[:]

            #Look up N2-H2 NIR CIA coefficients (external)
            if((in2!=-1) & (ih2!=-1)):
                k_n2h2 = n2h2cia(WAVEN)
                sum1[:] = sum1[:] + k_n2h2[:] * q[ilay,in2] * q[ilay,ih2]
                dtau_cia_layer[:,ilay,ih2] = dtau_cia_layer[:,ilay,ih2] + q[ilay,in2] * k_n2h2[:]
                dtau_cia_layer[:,ilay,in2] = dtau_cia_layer[:,ilay,in2] + q[ilay,ih2] * k_n2h2[:]

            tau_cia_layer[:,ilay] = sum1[:] * XFAC[ilay]
            dtau_cia_layer[:,ilay,:] = dtau_cia_layer[:,ilay,:] * XFAC[ilay]

                
        if ISPACE==WaveUnitEnum.Wavelength_um:
            tau_cia_layer[:,:] = tau_cia_layer[isort,:]
            dtau_cia_layer[:,:,:] = dtau_cia_layer[isort,:,:]

        if MakePlot==True:

            fig,ax1 = plt.subplots(1,1,figsize=(10,3))
            for ilay in range(Layer.NLAY):
                ax1.plot(WAVEC,tau_cia_layer[:,ilay])
            ax1.grid()
            plt.tight_layout()
            plt.show()
            
        return tau_cia_layer,dtau_cia_layer

    def optical_property_jacobian(self):
        """
        Gradients of the spectrum with respect to the state vector elements of the models of the aerosol optical
        properties (self.optical_gradients, filled by the models in subprofretg): the derivatives of the extinction and
        scattering cross sections and of the phase function at the wavelengths of Scatter (for each model) are
        interpolated to the calculation wavelengths as in calc_tau_dust and scloud11wave, and combined with the
        derivatives of the spectrum with respect to them from CIRSrad (self.dSPEC_KEXT, self.dSPEC_KSCA,
        self.dSPEC_PHASE)

        Each element of self.optical_gradients is a dictionary with:
            idust :: Aerosol population (index in Scatter)
            ix, nx :: First state vector element of the model and number of elements
            dKEXT, dKSCA(NWAVE_SCATTER,nx) :: Derivatives of Scatter.KEXT[:,idust] and Scatter.KSCA[:,idust]
            and, depending on Scatter.IMIE, dF, dG1, dG2(NWAVE_SCATTER,nx) (IMIE=0), dPHASE(NWAVE_SCATTER,NTHETA,nx)
            (IMIE=1) or dWLPOL(NWAVE_SCATTER,NLPOL,nx) (IMIE=2)

        The derivatives of the spectrum with respect to the phase functions are combined with the derivatives of the
        phase matrices of the multiple scattering calculation (including the Hansen normalisation), which are
        calculated by central differences of phase_matrices.

        Outputs
        ________

        dSPEC(NWAVE,NPATH,NX) :: Gradients of the spectrum
        """
        from archnemesis.Mie_Scattering_Derivatives import linear_interpolation_matrix
        from archnemesis.Multiple_Scattering_Adjoint import phase_matrices

        NWAVE = self.SpectroscopyX.NWAVE
        NPATH = self.PathX.NPATH
        dSPEC = np.zeros((NWAVE, NPATH, self.Variables.NX))
        if not self.optical_gradients or self.dSPEC_KEXT is None:
            return dSPEC

        WAVE = self.SpectroscopyX.WAVE
        Scatter = self.ScatterX
        pops = self.extra_rows['pops']

        #Relative step of the central differences of the phase matrices (phase_matrices is smooth in the phase
        #functions: in the CIRS scattering test case the derivatives change by less than 2e-8 between steps of 1e-7
        #and 1e-5)
        PHASE_STEP = 1e-6

        #Interpolation of the cross sections from Scatter.WAVE as in calc_tau_dust: natural cubic spline (linear for
        #2 points), replaced by linear interpolation where the spline gives a negative cross section or a scattering
        #cross section larger than the extinction
        BL = linear_interpolation_matrix(WAVE, Scatter.WAVE)
        if Scatter.NWAVE > 2:
            isort = np.argsort(Scatter.WAVE)
            spline = sp.interpolate.CubicSpline(np.asarray(Scatter.WAVE)[isort], np.eye(Scatter.NWAVE), bc_type='natural')
            BS = np.zeros((NWAVE, Scatter.NWAVE))
            BS[:, isort] = spline(WAVE)
        else:
            BS = BL

        #Phase function: double Henyey-Greenstein parameters interpolated linearly (scloud11wave_inputs).
        #Derivatives of the phase matrices with respect to F, G1 and G2 at each wavelength by central differences of
        #the phase matrix calculation of the multiple scattering core (Hansen normalisation), all populations and
        #parameters in one call (perturbed copies of the phase functions as separate populations)
        dPHASE_MATRICES = {}
        HG = Scatter.IMIE == AerosolPhaseFunctionCalculationModeEnum.HENYEY_GREENSTEIN
        if self.dSPEC_PHASE is not None:
            inputs = self.scloud11wave_inputs(WAVE, Scatter, self.SurfaceX, self.LayerX, self.MeasurementX, self.PathX,
                                              np.zeros(NWAVE))
        if self.dSPEC_PHASE is not None and HG:
            h = PHASE_STEP
            idusts = sorted({rec['idust'] for rec in self.optical_gradients})
            pa = np.repeat(inputs['phasarr'][idusts], 6, axis=0)      #(6*NPOP,NWAVE,2,NPHAS)
            for k in range(len(idusts)):
                for iparam in range(3):
                    pa[6*k + 2*iparam, :, 0, iparam] += h
                    pa[6*k + 2*iparam + 1, :, 0, iparam] -= h
            P = phase_matrices(np.ascontiguousarray(pa), Scatter.MU, Scatter.WTMU, Scatter.NPHI, Scatter.NF, int(Scatter.IMIE))
            for k, idust in enumerate(idusts):
                dPHASE_MATRICES[idust] = [(P[:, 6*k + 2*iparam] - P[:, 6*k + 2*iparam + 1]) / (2.0 * h) for iparam in range(3)]
            del P

        for rec in self.optical_gradients:
            idust = rec['idust']
            ipop = pops.index(idust)
            ix = slice(rec['ix'], rec['ix'] + rec['nx'])
            kext = BS @ Scatter.KEXT[:, idust]
            ksca = BS @ Scatter.KSCA[:, idust]
            linear_kext = ((kext < 0) & (ksca > 0)) | (kext < ksca)
            linear_ksca = ((ksca < 0) & (kext > 0)) | (kext < ksca)
            BKEXT = np.where(linear_kext[:, None], BL, BS)
            BKSCA = np.where(linear_ksca[:, None], BL, BS)
            dKEXT = BKEXT @ rec['dKEXT']                               #(NWAVE,NX of the model)
            dKSCA = BKSCA @ rec['dKSCA']
            for ipath in range(NPATH):
                dSPEC[:, ipath, ix] += self.dSPEC_KEXT[:, ipop, ipath][:, None] * dKEXT
                dSPEC[:, ipath, ix] += self.dSPEC_KSCA[:, ipop, ipath][:, None] * dKSCA

            if self.dSPEC_PHASE is None:
                continue
            if not HG:
                #Tabulated phase functions (IMIE=1) or Legendre expansions (IMIE=2): the phase functions passed to the
                #multiple scattering core (calc_phase) are linear in PHASE or WLPOL, so their derivative along each
                #state vector element is calc_phase of the derivatives. Phase matrices differentiated by central
                #differences along these directions (one pair of perturbed copies per element)
                name = 'PHASE' if Scatter.IMIE == AerosolPhaseFunctionCalculationModeEnum.MIE_THEORY else 'WLPOL'
                D = np.asarray(rec['d' + name], dtype=float)               #(NWAVE of Scatter,NTHETA or NLPOL,NX)
                nx = D.shape[2]
                Sd = copy.copy(Scatter)
                Sd.NDUST = nx
                setattr(Sd, name, D)
                dpa = np.transpose(Sd.calc_phase(Scatter.THETA, WAVE), (2, 0, 1))[:, :, ::-1]   #(NX,NWAVE,NTHETA) as phasarr
                base = inputs['phasarr'][idust]
                dmax = np.abs(dpa).max(axis=(1, 2))
                hk = PHASE_STEP * np.abs(base[:, 0]).max() / np.where(dmax > 0, dmax, 1.0)
                pa = np.repeat(base[None], 2 * nx, axis=0)
                for k in range(nx):
                    pa[2*k, :, 0] += hk[k] * dpa[k]
                    pa[2*k + 1, :, 0] -= hk[k] * dpa[k]
                P = phase_matrices(np.ascontiguousarray(pa), Scatter.MU, Scatter.WTMU, Scatter.NPHI, Scatter.NF, int(Scatter.IMIE))
                for k in range(nx):
                    if dmax[k] == 0:
                        continue
                    dP = (P[:, 2*k] - P[:, 2*k + 1]) / (2.0 * hk[k])
                    for ipath in range(NPATH):
                        dSPEC[:, ipath, rec['ix'] + k] += np.einsum('wfsab,wfsab->w', self.dSPEC_PHASE[ipath, :, idust], dP)
                del P
                continue
            for iparam, name in enumerate(('F', 'G1', 'G2')):
                dP = dPHASE_MATRICES[idust][iparam]                     #(NWAVE,NF+1,2,NMU,NMU)
                dparam = BL @ rec['d' + name]                           #(NWAVE,NX of the model)
                for ipath in range(NPATH):
                    dI = np.einsum('wfsab,wfsab->w', self.dSPEC_PHASE[ipath, :, idust], dP)
                    dSPEC[:, ipath, ix] += dI[:, None] * dparam
        return dSPEC

    ###############################################################################################

    def hydrostatic_height_derivatives(self, Atmosphere):
        """
        Rate of change of the heights of the profile with the temperature and molecular weight at each level, if the
        heights are recalculated with the hydrostatic equation (subprofretg with adjust_hydrostat and no retrieval
        of the pressure); used for the gradients of the layer properties

        Outputs
        ________

        dict(DHDT=..., DHDM=...) or an empty dict if the heights do not depend on the temperature
        """
        if (not self.adjust_hydrostat) or (self.Variables.JPRE != -1):
            return {}
        if Atmosphere.NLOCATIONS != 1:
            self.warn_once('hydrostatic_locations',
                           'hydrostatic_height_derivatives :: the rate of change of the layer properties with the '
                           'hydrostatic heights is not implemented for NLOCATIONS > 1; the gradients will not include it')
            return {}
        DHDT, DHDM = Atmosphere.calc_hydrostatH_derivatives()
        if Atmosphere.AMFORM == AtmosphericProfileFormatEnum.MOLECULAR_WEIGHT_DEFINED:
            DHDM = None
        return dict(DHDT=DHDT, DHDM=DHDM)

    ###############################################################################################

    def map2pro_layers(self, dSPEC, xmap):
        """
            FUNCTION NAME : map2pro_layers()

            DESCRIPTION : Maps the rate of change of the spectrum with the properties of each layer (output of CIRSrad)
                          onto the rate of change with the atmospheric profiles (map2pro), with all the layer
                          derivatives calculated by calc_layeringg (self.LayerX) and the extra derivatives of the
                          last call to CIRSrad (self.dSPEC_DELH, self.dSPEC_PRESS). Only the profiles with non-zero
                          functional derivatives in xmap are mapped.

            INPUTS :

                dSPEC(NWAVE,NVMR+2+NDUST,NLAYIN,NPATH) :: Rate of change of the spectrum with the layer properties
                xmap(NX,NVMR+2+NDUST,NP) :: Functional derivatives of the profiles with the state vector (subprofretg)

            OUTPUTS :

                dSPECOUT(NWAVE,NVMR+2+NDUST,NP,NPATH) :: Rate of change of the spectrum with the profiles

            CALLING SEQUENCE:

                dSPECOUT = ForwardModel.map2pro_layers(dSPEC, xmap)

            MODIFICATION HISTORY : Joe Penn (26/11/2026)
        """
        atm = self.AtmosphereX
        Layer = self.LayerX
        NPAR = atm.NVMR+2+atm.NDUST

        #Profiles that need to be mapped
        incpar = [i for i in range(NPAR) if np.mean(xmap[:,i,:])!=0.0]
        if len(incpar)==0:
            return np.zeros((self.SpectroscopyX.NWAVE,NPAR,atm.NP,self.PathX.NPATH))

        return map2pro(dSPEC,self.SpectroscopyX.NWAVE,atm.NVMR,atm.NDUST,atm.NP,self.PathX.NPATH,self.PathX.NLAYIN,
                       self.PathX.LAYINC,Layer.DTE,Layer.DAM,Layer.DCO,INCPAR=incpar,
                       DAM_T=Layer.DAM_T,DCO_T=Layer.DCO_T,DCO_M=Layer.DCO_M,DMDQ=atm.calc_dmolwt_dvmr(),DAM_M=Layer.DAM_M,
                       DTE_M=Layer.DTE_M,DSPEC_DELH=self.dSPEC_DELH,DLNDELH_T=Layer.DLNDELH_T,DLNDELH_M=Layer.DLNDELH_M,
                       DSPEC_PRESS=self.dSPEC_PRESS,DLNP_T=Layer.DLNP_T,DLNP_M=Layer.DLNP_M)

    ###############################################################################################

    def renormalise_dust_xmap(self, xmap):
        """
        Correct the functional derivatives of the aerosol profiles (xmap) for the renormalisation
        applied in calc_tau_dust() to the aerosol populations listed in AtmosphereX.DUST_RENORMALISATION
        (models 32 and 47), whose layer amounts are scaled so that the column adds up to 1e4*tau.

        Since the layer amounts are linear in the profile (CONT = DCO @ DUST), the renormalisation is
        equivalent to scaling the profile D by F = S/(w.D), with S = 1e4*tau and w = sum of DCO over layers, so

            d(F D)/dx = F ( dD/dx - D (w.dD/dx)/(w.D) ) + D/(w.D) dS/dx

        where dS/dx is only non-zero for the state vector element holding tau.

        @param xmap: array (NX,NVMR+2+NDUST,NP)
            Functional derivatives of the atmospheric profiles with respect to the state vector
        """
        atm = self.AtmosphereX
        if len(atm.DUST_RENORMALISATION)==0:
            return xmap

        if xmap.ndim!=3:
            _lgr.warning('renormalise_dust_xmap :: aerosol renormalisation not accounted for in the gradients with multiple locations')
            return xmap

        w = self.LayerX.DCO.sum(axis=0)   #d(sum of layer amounts)/d(profile) (NP)

        xmap = xmap.copy()
        for idust,tau in atm.DUST_RENORMALISATION.items():
            ipar = atm.NVMR + 1 + idust
            D = atm.DUST[:,idust]
            wD = w @ D
            S = 1.0e4 * tau
            X = xmap[:,ipar,:]
            X = S/wD * (X - np.outer(X @ w, D)/wD)
            if idust in atm.DUST_RENORMALISATION_IX:
                ix = atm.DUST_RENORMALISATION_IX[idust]
                dtaudx = tau if self.Variables.LX[ix]==1 else 1.0
                X[ix,:] += D/wD * 1.0e4 * dtaudx
            else:
                _lgr.warning(f'renormalise_dust_xmap :: state vector index of tau unknown for aerosol {idust}; gradient wrt tau omitted')
            xmap[:,ipar,:] = X

        return xmap

    ###############################################################################################

    def calc_tau_dust(self, WAVEC=None, Scatter=None, Layer=None, MakePlot=False):
        """
        Calculate the aerosol opacity in each atmospheric layer

        @param WAVEC: int
            Wavenumber (cm-1) or wavelength array (um)
        @param Scatter: class
            Scatter:: Python class defining the optical properties of the aerosols in the atmosphere
        @param Layer: class
            Layer :: Python class defining the layering scheme to be applied in the calculations

        Outputs
        ________

        TAUDUST(NWAVE,NLAY,NDUST) :: Aerosol opacity for each aerosol type and each layer (from extinction coefficients)
        TAUCLSCAT(NWAVE,NLAY,NDUST) :: Aerosol scattering opacity for each aerosol type and each layer
        dTAUDUSTdq(NWAVE,NLAY,NDUST) :: Rate of change of the aerosol opacity with the dust abundance
        dTAUCLSCATdq(NWAVE,NLAY,NDUST) :: Rate of change of the aerosol scattering opacity with dust abundance
        """

        # Initialising variables
        if WAVEC is None:
            WAVEC = self.SpectroscopyX.WAVE
        if Scatter is None:
            Scatter = self.ScatterX
        if Layer is None:
            Layer = self.LayerX

        #from scipy import interpolate
        if self.Scatter.NDUST > 0:
            if (WAVEC.min() < Scatter.WAVE.min()) & (WAVEC.max() > Scatter.WAVE.min()):
                _lgr.info(f"spectral range for calculation =  {(WAVEC.min(),'-',WAVEC.max())}")
                _lgr.info(f"spectra range for optical properties =  {(Scatter.WAVE.min(),'-',Scatter.WAVE.max())}")
                raise ValueError('error calc_tau_dust :: Spectral range for calculation is outside of range in which the Aerosol properties are defined')
            
        # Calculating the opacity at each vertical layer for each dust population
        NWAVEC = len(WAVEC)
        TAUDUST = np.zeros((NWAVEC, Layer.NLAY, Scatter.NDUST))
        TAUCLSCAT = np.zeros((NWAVEC, Layer.NLAY, Scatter.NDUST))
        dTAUDUSTdq = np.zeros((NWAVEC, Layer.NLAY, Scatter.NDUST))
        dTAUCLSCATdq = np.zeros((NWAVEC, Layer.NLAY, Scatter.NDUST))

        for i in range(Scatter.NDUST):
            if i in self.AtmosphereX.DUST_RENORMALISATION.keys():
                S = Layer.CONT[:, i].sum()
                c = 1e4 * self.AtmosphereX.DUST_RENORMALISATION[i]
                #Layer.CONT is renormalised in place, so the rates of change of the layer amounts with the temperature
                #and molecular weight profiles are renormalised with it. Both leave renormalised values unchanged, so
                #calling this function again on the same Layer does not change them
                for D in (Layer.DCO_T, Layer.DCO_M):
                    if D is not None:
                        D[:, :, i] = c / S * (D[:, :, i] - np.outer(Layer.CONT[:, i], D[:, :, i].sum(axis=0)) / S)
                Layer.CONT[:, i] = Layer.CONT[:, i] / S * c

            if Scatter.NWAVE > 2:
                #Natural cubic spline, as cspline/csplint in cirsrad_wave.f
                isort = np.argsort(Scatter.WAVE)
                wsort = np.asarray(Scatter.WAVE)[isort]
                if (WAVEC.min() < wsort[0]) or (WAVEC.max() > wsort[-1]):
                    raise ValueError('error calc_tau_dust :: Spectral range for calculation is outside of range in which the Aerosol properties are defined')
                f_kext =sp.interpolate.CubicSpline(wsort, Scatter.KEXT[isort, i], bc_type='natural')
                f_ksca =sp.interpolate.CubicSpline(wsort, Scatter.KSCA[isort, i], bc_type='natural')
            else:
                f_kext =sp.interpolate.interp1d(Scatter.WAVE, Scatter.KEXT[:, i])
                f_ksca =sp.interpolate.interp1d(Scatter.WAVE, Scatter.KSCA[:, i])

            kext = f_kext(WAVEC)
            ksca = f_ksca(WAVEC)

            # Replace invalid values using original arrays
            invalid_ksca = (ksca < 0) & (kext > 0)
            invalid_kext = (kext < 0) & (ksca > 0)
            invalid_both = (kext < ksca)

            if np.any(invalid_ksca):
                ksca[invalid_ksca] =sp.interpolate.interp1d(Scatter.WAVE, Scatter.KSCA[:, i], fill_value="extrapolate")(WAVEC[invalid_ksca])
            if np.any(invalid_kext):
                kext[invalid_kext] =sp.interpolate.interp1d(Scatter.WAVE, Scatter.KEXT[:, i], fill_value="extrapolate")(WAVEC[invalid_kext])
            if np.any(invalid_both):
                kext[invalid_both] =sp.interpolate.interp1d(Scatter.WAVE, Scatter.KEXT[:, i], fill_value="extrapolate")(WAVEC[invalid_both])
                ksca[invalid_both] =sp.interpolate.interp1d(Scatter.WAVE, Scatter.KSCA[:, i], fill_value="extrapolate")(WAVEC[invalid_both])

            # Calculating the opacity at each layer
            for j in range(Layer.NLAY):
                DUSTCOLDENS = Layer.CONT[j, i]  # particles/m2
                TAUDUST[:, j, i] = kext * cm2_to_m2 * DUSTCOLDENS
                TAUCLSCAT[:, j, i] = ksca * cm2_to_m2 * DUSTCOLDENS
                dTAUDUSTdq[:, j, i] = kext * cm2_to_m2  # dtau/dAMOUNT (m2)
                dTAUCLSCATdq[:, j, i] = ksca * cm2_to_m2  # dtau/dAMOUNT (m2)

        return TAUDUST, TAUCLSCAT, dTAUDUSTdq, dTAUCLSCATdq

    def calc_tau_rayleigh(self,IRAY=None,ISPACE=None,WAVEC=None,ID=None,ISO=None,Layer=None,MakePlot=False):
        """
        Function to calculate the Rayleigh scattering opacity in each atmospheric layer,

        Inputs
        ________

        IRAY :: Flag indicating the type of Rayleigh scattering to be applied
        ISPACE :: Flag indicating the spectral units (0) Wavenumber in cm-1 (1) Wavelegnth (um)
        WAVEC :: Wavenumber (cm-1) or wavelength array (um)
        ID(NGAS) :: Radtran ID of each atmospheric gas
        ISO(NGAS) :: Radtran ID of each isotope
        Layer :: Python class defining the layering scheme to be applied in the calculations


        Optional inputs
        ________________
        
        MakePlot :: If True, a summary plot of the Rayleigh scattering optical depth is generated

        Outputs
        ________

        TAURAY(NWAVE,NLAY) :: Rayleigh scattering opacity in each layer
        dTAURAY(NWAVE,NLAY,NVMR) :: Rate of change of the Rayleigh scattering opacity in each layer with the amount of
                                    each gas (the same for all gases unless the cross section depends on the composition,
                                    IRAY=4)
        """
        
       #Initialising variables
        if IRAY is None:
            IRAY = self.ScatterX.IRAY
        if ISPACE is None:
            ISPACE = WaveUnitEnum(self.MeasurementX.ISPACE)
        if WAVEC is None:
            WAVEC = self.SpectroscopyX.WAVE
        if ID is None:
            ID = self.AtmosphereX.ID
        if ISO is None:
            ISO = self.AtmosphereX.ISO
        if Layer is None:
            Layer = self.LayerX
        
        NVMR = len(ID)
        if IRAY==RayleighScatteringModeEnum.NOT_INCLUDED:  #No Rayleigh scattering
            TAURAY = np.zeros((len(WAVEC),Layer.NLAY))
            dTAURAY = np.zeros((len(WAVEC),Layer.NLAY,NVMR))
        elif IRAY==RayleighScatteringModeEnum.GAS_GIANT_ATM: #Gas giant atmosphere
            TAURAY,dTAURAY = calc_tau_rayleighj(ISPACE,WAVEC,Layer.TOTAM) #(NWAVE,NLAY)
            dTAURAY = np.repeat(dTAURAY[:,:,None],NVMR,axis=2)
        elif IRAY==RayleighScatteringModeEnum.C02_DOMINATED_ATM:
            TAURAY,dTAURAY = calc_tau_rayleighv2(ISPACE,WAVEC,Layer.TOTAM) #(NWAVE,NLAY)
            dTAURAY = np.repeat(dTAURAY[:,:,None],NVMR,axis=2)
        elif IRAY==RayleighScatteringModeEnum.JOVIAN_AIR: #Jovian air
            TAURAY,dTAURAY = calc_tau_rayleighls_gas(ISPACE,WAVEC,ID,ISO,(Layer.PP.T/Layer.PRESS).T,Layer.TOTAM)
        else:
            raise ValueError('error in CIRSrad :: IRAY = '+str(IRAY)+' type has not been implemented yet')
            
        #Making summary plot if required
        if MakePlot==True:

            fig,ax1 = plt.subplots(1,1,figsize=(7,4))
            ax1.plot(WAVEC,np.sum(TAURAY,axis=1))
            ax1.grid()
            if ISPACE==WaveUnitEnum.Wavenumber_cm:
                vlabel = 'Wavenumber (cm$^{-1}$)'
            elif ISPACE==WaveUnitEnum.Wavelength_um:
                vlabel = r'Wavelength ($\mu$m)'
            ax1.set_xlabel(vlabel)
            ax1.set_ylabel('Rayleigh scattering optical depth')
            ax1.set_facecolor('lightgray')
            plt.tight_layout()
            plt.show()
        return TAURAY,dTAURAY

    def calc_tau_gas(self):
        """
        Calculate the aerosol opacity in each atmospheric layer

        Inputs
        ________
        
        Measurement :: Measurement class
        Spectroscopy :: Spectroscopy class
        Layer :: Layer class 

        Outputs
        ________

        TAUGAS(NWAVE,NG,NLAY) :: Gaseous opacity in each layer for each g-ordinate (NG=1 if line-by-line)

        """

        #Calculating the gaseous line opacity in each layer
        ########################################################################################################

        if self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_TABLES:  #LBL-table

            TAUGAS = np.zeros((self.SpectroscopyX.NWAVE,self.SpectroscopyX.NG,self.LayerX.NLAY,self.SpectroscopyX.NGAS))  #Vertical opacity of each gas in each layer

            #Calculating the cross sections for each gas in each layer
            k = self.SpectroscopyX.calc_klbl(self.LayerX.NLAY,self.LayerX.PRESS/atm_to_pascal,self.LayerX.TEMP,WAVECALC=self.SpectroscopyX.WAVE)

            for i in range(self.SpectroscopyX.NGAS):
                IGAS = np.where( (self.AtmosphereX.ID==self.SpectroscopyX.ID[i]) & (self.AtmosphereX.ISO==self.SpectroscopyX.ISO[i]) )
                IGAS = IGAS[0]

                #Calculating vertical column density in each layer
                VLOSDENS = self.LayerX.AMOUNT[:,IGAS].T * cm2_to_m2   #cm-2

                #Calculating vertical opacity for each gas in each layer
                TAUGAS[:,0,:,i] = k[:,:,i] * VLOSDENS

            #Combining the gaseous opacity in each layer
            TAUGAS = np.sum(TAUGAS,3) #(NWAVE,NG,NLAY)

            #Removing necessary data to save memory
            del k

        elif self.SpectroscopyX.ILBL == SpectralCalculationModeEnum.K_TABLES:    #K-table

            #Calculating the k-coefficients for each gas in each layer
            k_gas,dkgasdT = self.SpectroscopyX.calc_kg(self.LayerX.NLAY,self.LayerX.PRESS/atm_to_pascal,self.LayerX.TEMP,WAVECALC=self.SpectroscopyX.WAVE) # (NWAVE,NG,NLAY,NGAS)

            f_gas = np.zeros((self.SpectroscopyX.NGAS,self.LayerX.NLAY))
            #utotl = np.zeros(self.LayerX.NLAY)
            for i in range(self.SpectroscopyX.NGAS):
                IGAS = np.where( (self.AtmosphereX.ID==self.SpectroscopyX.ID[i]) & (self.AtmosphereX.ISO==self.SpectroscopyX.ISO[i]) )
                IGAS = IGAS[0]

                #When using gradients
                f_gas[i,:] = self.LayerX.AMOUNT[:,IGAS[0]] * cm2_to_m2  #Vertical column density of the radiatively active gases in cm-2

            #Combining the k-distributions of the different gases in each layer
            k_layer,dk_layer = k_overlapg_fast(self.SpectroscopyX.DELG,k_gas,dkgasdT,f_gas)

            #Calculating the opacity of each layer
            TAUGAS = k_layer #(NWAVE,NG,NLAY)

            #Removing necessary data to save memory
            del k_gas
            del k_layer

        else:
            raise ValueError(f'error in CIRSrad :: ILBL must be either {SpectralCalculationModeEnum(0)} or {SpectralCalculationModeEnum(2)}')
        return TAUGAS


    ###############################################################################################
    ###############################################################################################
    # MULTIPLE SCATTERING ROUTINES
    ###############################################################################################
    ###############################################################################################
    
    def scloud11wave(
            self, 
            WAVE        : np.ndarray, 
            Scatter     : ans.Scatter_0, 
            Surface     : ans.Surface_0, 
            Layer       : ans.Layer_0, 
            Measurement : ans.Measurement_0, 
            Path        : Path_0, 
            SOLAR       : np.ndarray
    ) -> np.ndarray: # [NWAVE]
        """
            Compute emergent intensity at top of multilayer cloud using the
            matrix operator algorithm.  Diffuse incident radiation is allowed
            at the bottom and single-beam incident radiation (sunlight) at
            the top. 

            If the emission angle is >90, then it is assumed that the observer is
            at the surface or bottom atmospheric layer and looking up. If the emission
            angle is <90, then it is assumed that the observer is at the top of the
            atmosphere and looking down towards the surface.
    
            Inputs
            ________

            WAVE :: Calculation wavelengths or wavenumbers
            Scatter :: Python class defining the scattering setup
            Surface :: Python class defining the surface setup
            Layer :: Python class defining the properties of each layer including the optical depths
            Measurement :: Python class defining the measurement
            Path :: Python class defining the calculation paths (i.e. viewing angles)
            SOLAR(NWAVE) :: Solar flux 

            Outputs
            ________

            SPECOUT(NWAVE) :: Modelled radiance 

        """
        
        
        from archnemesis.Multiple_Scattering_Core import scloud11wave_core

        inputs = self.scloud11wave_inputs(WAVE, Scatter, Surface, Layer, Measurement, Path, SOLAR)
        NWAVE, NG = Layer.TAUTOT.shape[0], Layer.TAUTOT.shape[1]
        NCONT = Scatter.NDUST

        # Calculate the fraction of each aerosol scattering
        FRAC = np.zeros((NWAVE, Layer.NLAY, NCONT))
        iiscat = np.where(Layer.TAUSCAT > 0.0)
        if iiscat[0].size > 0:
            FRAC[iiscat[0], iiscat[1], 0:Scatter.NDUST] = (
                Layer.TAUCLSCAT[iiscat[0], iiscat[1], :].T /
                Layer.TAUSCAT[iiscat[0], iiscat[1]]
            ).T
        FRAC = np.transpose(FRAC, (0, 2, 1))  #(NWAVE,NCONT,NLAY)
        _lgr.debug(f'{FRAC=}')

        # Single scattering albedo
        OMEGA = np.zeros((NWAVE, NG, Layer.NLAY))
        iin = np.where(Layer.TAUTOT > 0.0)
        if iin[0].size > 0:
            OMEGA[iin[0], iin[1], iin[2]] = (
                (Layer.TAURAY[iin[0], iin[2]] + Layer.TAUSCAT[iin[0], iin[2]]) /
                Layer.TAUTOT[iin[0], iin[1], iin[2]]
            )
        _lgr.debug(f'{OMEGA=}')

        # Core function call
        SPEC = scloud11wave_core(
            **inputs,
            omegas_s=OMEGA[:,:,:],
            lfrac=FRAC,
            idouble=Scatter.IDOUBLE,
            nthreads=self.scattering_threads,
        )

        SPEC = np.transpose(SPEC, (2, 1, 0))
        return SPEC

    ###############################################################################################

    def scloud11wave_inputs(self, WAVE, Scatter, Surface, Layer, Measurement, Path, SOLAR):
        """
        Inputs of the multiple scattering calculation (scloud11wave_core and scloud11wave_adjoint) that do not depend
        on how the scattering in each layer is described: phase functions, boundary conditions, geometry, Planck
        function and optical depths of each layer.

        Inputs
        ________

        As scloud11wave

        Outputs
        ________

        inputs :: Dictionary with the arguments phasarr, radg, sol_angs, emiss_angs, solar, aphis, lowbc,
                  brdf_matrix, mu1, wt1, nf, vwaves, bnu, taus, tauray, nphi, iray, imie
        """

        NWAVE = Layer.TAUTOT.shape[0]
        if NWAVE!=len(WAVE):
            _lgr.info(NWAVE,len(WAVE))
            raise ValueError('error in scloud11wave :: number of calculation wavelengths is not correct')

        # Scatter parameters
        MU = Scatter.MU
        WTMU = Scatter.WTMU
        NF = Scatter.NF
        NPHI = Scatter.NPHI
        NTHETA = len(Scatter.THETA)
        IRAY = Scatter.IRAY
        IMIE = Scatter.IMIE
        NCONT = Scatter.NDUST
        _lgr.debug(f'{MU=} {WTMU=} {NF=} {NPHI=} {NTHETA=} {IRAY=} {IMIE=} {NCONT=}')

        # Path parameters
        VWAVES = WAVE
        SOL_ANGS = Path.SOL_ANG
        EMISS_ANGS = Path.EMISS_ANG
        AZI_ANGS = Path.AZI_ANG
        _lgr.debug(f'{VWAVES=} {SOL_ANGS=} {EMISS_ANGS=} {AZI_ANGS=}')

        # Surface parameters
        RADGROUND = np.zeros((NWAVE,Scatter.NMU))
        ALBEDO = np.zeros(NWAVE)
        EMISSIVITY = np.zeros(NWAVE)
        LOWBC = Surface.LOWBC

        if Surface.GASGIANT or (Surface.TSURF <= 0.0):  # No surface
            RADGROUND[:,:] = planck(Measurement.ISPACE, WAVE, Layer.TEMP[0])[:, None]
        else:
            bbsurf = planck(Measurement.ISPACE, WAVE, Surface.TSURF)
            EMISSIVITY[:] = sp.interpolate.interp1d(Surface.VEM, Surface.EMISSIVITY)(WAVE)
            for imu in range(Scatter.NMU):
                RADGROUND[:,imu] = bbsurf * EMISSIVITY

        if (not Surface.GASGIANT) and (Surface.LOWBC != LowerBoundaryConditionEnum.THERMAL):
            BRDF_matrix = self.calc_brdf_matrix(WAVEC=WAVE, Surface=Surface, Scatter=Scatter)  #(NWAVE,NMU,NMU,NF+1)
        else:
            BRDF_matrix = np.zeros((NWAVE, Scatter.NMU, Scatter.NMU, Scatter.NF+1))

        _lgr.debug(f'{RADGROUND=} {ALBEDO=} {EMISSIVITY=} {LOWBC=}')

        # Layers
        BB = np.zeros(Layer.TAURAY.shape)  #Blackbody in each layer
        for ilay in range(Layer.NLAY):
            BB[:,ilay] = planck(Measurement.ISPACE, WAVE, Layer.TEMP[ilay])
        TAU = Layer.TAUTOT
        TAURAY = Layer.TAURAY
        _lgr.debug(f'{BB=} {TAU=} {TAURAY=}')

        # Phase function
        PHASE_ARRAY = np.zeros((Scatter.NDUST, NWAVE, 2, NTHETA))
        if Scatter.IMIE == AerosolPhaseFunctionCalculationModeEnum.HENYEY_GREENSTEIN:
            for i in range(Scatter.NDUST):
                PHASE_ARRAY[i, :, 0, -1] = np.interp(VWAVES,Scatter.WAVE,Scatter.F.T[i])
                PHASE_ARRAY[i, :, 0, -2] = np.interp(VWAVES,Scatter.WAVE,Scatter.G1.T[i])
                PHASE_ARRAY[i, :, 0, -3] = np.interp(VWAVES,Scatter.WAVE,Scatter.G2.T[i])
        else:
            PHASE_ARRAY[:, :, 0, :] = np.transpose(Scatter.calc_phase(Scatter.THETA, WAVE), (2, 0, 1))

        PHASE_ARRAY[:, :, 1, :] = np.cos(Scatter.THETA * np.pi / 180)
        _lgr.debug(f'{PHASE_ARRAY=}')

        return dict(
            phasarr=PHASE_ARRAY[:, :, :, ::-1],
            radg=RADGROUND,
            sol_angs=SOL_ANGS,
            emiss_angs=EMISS_ANGS,
            solar=SOLAR,
            aphis=AZI_ANGS,
            lowbc=LOWBC,
            brdf_matrix=BRDF_matrix,
            mu1=MU,
            wt1=WTMU,
            nf=NF,
            vwaves=VWAVES,
            bnu=BB[:,:],
            taus=TAU[:,:,:],
            tauray=TAURAY[:,:],
            nphi=NPHI,
            iray=IRAY,
            imie=IMIE,
        )

    ###############################################################################################

    def scloud11waveg(self, WAVE, Scatter, Surface, Layer, Measurement, Path, SOLAR, dTAUTOT_LAYINC):
        """
        Radiance with the multiple scattering calculation (as scloud11wave) and its gradients with respect to the
        amounts of the gases and aerosols and the temperature of each layer, and the surface temperature.

        The derivatives of the radiance with respect to the optical depths, scattering optical depths, Planck
        function and ground radiance of each layer are calculated in reverse mode (scloud11wave_adjoint in
        Multiple_Scattering_Adjoint), and then combined with the derivatives of these properties with respect to the
        layer amounts and temperatures (dTAUTOT_LAYINC, dTAURAY, dTAUCLSCAT and the Planck function).

        Inputs
        ________

        As scloud11wave, and
        dTAUTOT_LAYINC(NWAVE,NG,NPAR,NLAYIN,NPATH) :: Derivatives of the line-of-sight opacities: NVMR+2+NDUST rows
            for the layer properties and the extra rows of append_gradient_rows (self.extra_rows)

        Outputs
        ________

        SPEC(NWAVE,NG,NPATH) :: Modelled radiance
        dSPEC(NWAVE,NG,NPAR,NLAYIN,NPATH) :: Gradients with respect to the properties of each layer in each path (the
            rows for the aerosol scattering cross sections, self.extra_rows['ksca'], are filled here)
        dTSURF(NWAVE,NG,NPATH) :: Gradients with respect to the surface temperature
        self.dSPEC_PHASE(NPATH,NWAVE,NCONT,NF+1,2,NMU,NMU) :: Gradients with respect to the phase matrices of each
            aerosol population (summed over g-ordinates), if any population has optical property derivatives
        """

        from archnemesis.Multiple_Scattering_Adjoint import scloud11wave_adjoint

        inputs = self.scloud11wave_inputs(WAVE, Scatter, Surface, Layer, Measurement, Path, SOLAR)
        NWAVE, NG = Layer.TAUTOT.shape[0], Layer.TAUTOT.shape[1]
        NVMR = self.AtmosphereX.NVMR
        NCONT = Scatter.NDUST

        adj = scloud11wave_adjoint(
            **inputs,
            tauclscat=Layer.TAUCLSCAT,
            delg=self.SpectroscopyX.DELG,
            idouble=Scatter.IDOUBLE,
            nthreads=self.scattering_threads,
        )
        SPEC = np.transpose(adj.rad, (2, 1, 0))  #(NWAVE,NG,NPATH)

        #Derivatives of the Planck function and of the ground radiance with respect to temperature
        dBBdT = np.zeros((NWAVE, Layer.NLAY))
        for ilay in range(Layer.NLAY):
            _, dBBdT[:, ilay] = planckg(Measurement.ISPACE, WAVE, Layer.TEMP[ilay])
        no_surface = Surface.GASGIANT or (Surface.TSURF <= 0.0)
        if not no_surface:
            EMISSIVITY = sp.interpolate.interp1d(Surface.VEM, Surface.EMISSIVITY)(WAVE)
            _, dBSURFdT = planckg(Measurement.ISPACE, WAVE, Surface.TSURF)

        dSPEC = np.zeros((NWAVE, NG, dTAUTOT_LAYINC.shape[2], Path.NLAYIN.max(), Path.NPATH))
        dTSURF = np.zeros((NWAVE, NG, Path.NPATH))
        for ipath in range(Path.NPATH):
            NLAYIN = Path.NLAYIN[ipath]
            lay = Path.LAYINC[:NLAYIN, ipath]
            scale = Path.SCALE[:NLAYIN, ipath]

            dI_tau = np.transpose(adj.dtau[ipath], (1, 0, 2))[:, :, lay]            #(NWAVE,NG,NLAYIN)
            dI_ray = np.transpose(adj.dray[ipath], (1, 0, 2))[:, :, lay]
            dI_cl = np.transpose(adj.dcl[ipath], (1, 0, 2, 3))[:, :, lay, :]        #(NWAVE,NG,NLAYIN,NCONT)
            dI_bb = np.transpose(adj.dbb[ipath], (1, 0, 2))[:, :, lay]
            dI_rg = np.transpose(adj.drg[ipath], (1, 0, 2)).sum(axis=2)             #(NWAVE,NG)

            #Total optical depth (dTAUTOT_LAYINC is along the line of sight, the scattering calculation uses the vertical optical depths)
            d = dI_tau[:, :, None, :] * dTAUTOT_LAYINC[:, :, :, :NLAYIN, ipath] / scale
            #Rayleigh scattering optical depth (amounts of all gases)
            if self.dTAURAY is not None:
                d[:, :, :NVMR, :] += dI_ray[:, :, None, :] * np.transpose(self.dTAURAY[:, lay, :], (0, 2, 1))[:, None, :, :]
            #Aerosol scattering optical depths
            for icont in range(NCONT):
                d[:, :, NVMR+1+icont, :] += dI_cl[:, :, :, icont] * self.dTAUCLSCAT[:, lay, icont][:, None, :]
            #Scattering cross sections of the populations with optical property derivatives
            extra = self.extra_rows
            if extra is not None:
                for irow, icont in zip(extra['ksca'], extra['pops']):
                    d[:, :, irow, :] += dI_cl[:, :, :, icont] * (Layer.CONT[lay, icont] * cm2_to_m2)[None, None, :]
            #Planck function
            d[:, :, NVMR, :] += dI_bb * dBBdT[:, lay][:, None, :]
            #Lower boundary
            if no_surface:
                il0 = np.where(lay == 0)[0]
                if il0.size > 0:
                    d[:, :, NVMR, il0[0]] += dI_rg * dBBdT[:, 0][:, None]
            else:
                dTSURF[:, :, ipath] = dI_rg * (dBSURFdT * EMISSIVITY)[:, None]
            dSPEC[:, :, :, :NLAYIN, ipath] = d

        #Derivatives with respect to the phase matrices of the aerosol populations (summed over g)
        if self.extra_rows is not None and len(self.extra_rows['pops']) > 0:
            self.dSPEC_PHASE = adj.dph          #(NPATH,NWAVE,NCONT,NF+1,2,NMU,NMU)

        return SPEC, dSPEC, dTSURF




    ###############################################################################################
    def calc_brdf_matrix(self,WAVEC=None,Scatter=None,Surface=None):
        """
        Calculate the Bidirectional Reflectance Distribution Function (BRDF) of the surface
        in the matrix form required by the multiple scattering doubling method
 
        Inputs
        ________

        Scatter :: Python class defining the scattering setup
        Surface :: Python class defining the Surface
        WAVE(NWAVE) :: Calculation wavelengths

        Outputs
        ________

        Reflectivity(NWAVE,NMU,NMU,NF+1) :: Surface BRDF matrix
        """

       #Initialising variables
        if WAVEC is None:
            WAVEC = self.SpectroscopyX.WAVE
        if Scatter is None:
            Scatter = self.ScatterX
        if Surface is None:
            Surface = self.SurfaceX

        #Calculating the bidirectional reflectance at the required angles
        #######################################################################

        NWAVE = len(WAVEC)
        dphi = 2.0*np.pi/Scatter.NPHI
        
        #Reversing the quadrature angles (that's how it is done in the doubling method)
        mu = np.zeros(Scatter.NMU)
        mu[:] = Scatter.MU[::-1]
        
        BRDF_mat = np.zeros((NWAVE,Scatter.NMU,Scatter.NMU,Scatter.NF+1))
        if Surface.LOWBC == LowerBoundaryConditionEnum.LAMBERTIAN: #Lambertian reflection (isotropic)
            
            #We only need to calculate the BRDF in one angle since it will be the same everywhere
            BRDFx = Surface.calc_BRDF(WAVEC,[0.],[0.],[0.])[:,0] #(NWAVE)
            BRDF_mat[:,:,:,0] = BRDFx[:,None,None]

        elif Surface.LOWBC in (LowerBoundaryConditionEnum.HAPKE,):  #Anisotropic reflection

            # Create indices for broadcasting
            j, i, k = np.meshgrid(np.arange(Scatter.NMU), np.arange(Scatter.NMU), np.arange(Scatter.NPHI+1), indexing="ij")

            # Compute angles
            EMISS_ANG = (np.arccos(mu[i]) * 180.0 / np.pi).ravel()
            SOL_ANG = (np.arccos(mu[j]) * 180.0 / np.pi).ravel()
            AZI_ANG = ((k * dphi) * 180.0 / np.pi).ravel()

            BRDF = Surface.calc_BRDF(WAVEC,SOL_ANG,EMISS_ANG,AZI_ANG) #(NWAVE,NTHETA)

            #Integrating the reflectance over the azimuth direction
            #####################################################################################
        
            ix = 0
            for j in range(Scatter.NMU):   #SOL_ANG
                for i in range(Scatter.NMU):  #EMISS_ANG
                    for k in range(Scatter.NPHI+1):  #AZI_ANG
                        phi = k*dphi
                        for ic in range(Scatter.NF+1):

                            wphi = 1.0*dphi
                            if k==0:
                                wphi = 0.5*dphi
                            elif k==Scatter.NPHI:
                                wphi = 0.5*dphi

                            #if ic==0:
                            #    wphi = wphi/(2.0*np.pi)
                            #else:
                            #    wphi = wphi/np.pi
                            wphi = wphi/(2.0*np.pi)

                            BRDF_mat[:,i,j,ic] += wphi * BRDF[:,ix] * np.cos(ic*phi)

                        ix += 1

        return BRDF_mat


    ###############################################################################################
    ###############################################################################################
    # ERROR CHECKS
    ###############################################################################################
    ###############################################################################################

    ###############################################################################################

    def check_gas_spec_atm(self):
        """
        Check whether the gases in the Spectroscopy class are present in the Atmosphere
        """
        from archnemesis.Data import gas_info
        
        for icase in range(self.SpectroscopyX.NGAS):
            gasID = self.SpectroscopyX.ID[icase]
            isoID = self.SpectroscopyX.ISO[icase]
            
            if not any(id_val == gasID and iso_val == isoID for id_val, iso_val in zip(self.AtmosphereX.ID, self.AtmosphereX.ISO)):
                known_gas_ids = ', '.join([f"({gid},{isoid}) [{gas_info[str(gid)]['name']}(iso:{isoid})]" for gid, isoid in zip(self.AtmosphereX.ID,self.AtmosphereX.ISO)])
                msg = f'Atmosphere has been defined with the following (gasID,isoID) pairs: {known_gas_ids}'
                raise ValueError(f"error in check_gas_spec_atm :: No match found for gasID={gasID} and isoID={isoID} [{gas_info[str(gasID)]['name']}(iso:{isoID})] from Spectroscopy in Atmosphere. {msg}")

    def check_wave_range_consistency(self,rel_tolerance=1.0e-6):
        """
        Check whether the wavelength range at which the different classes are listed covers well the calculation wavelengths
        """
        
        wavecalc_min,wavecalc_max = self.MeasurementX.calc_wave_range(IGEOM=None,apply_doppler=True)
        
        # Retrieve min and max wavelengths for calculations
        wavespec_min = self.SpectroscopyX.WAVE.min()
        wavespec_max = self.SpectroscopyX.WAVE.max()
        
        # Retrieve min and max wavelengths for aerosols (scatter)
        if self.ScatterX.NDUST > 0:
            wavetau_min = self.ScatterX.WAVE.min()
            wavetau_max = self.ScatterX.WAVE.max()
        else:
            wavetau_min = 0.
            wavetau_max = 1.0e12
        
        # Apply tolerance check
        if (wavespec_min > (1. + rel_tolerance) * wavecalc_min) or (wavespec_max < (1. - rel_tolerance) * wavecalc_max):
            _lgr.warning(
                        f"Spectroscopy wavelength range [{wavespec_min}, {wavespec_max}] does not fully cover "
                        f"the calculation wavelength range [{wavecalc_min}, {wavecalc_max}] "
                        )
        
        # Apply tolerance check
        if (wavetau_min > (1. + rel_tolerance) * wavecalc_min) or (wavetau_max < (1. - rel_tolerance) * wavecalc_max):
            _lgr.warning(
                        f"Aerosol wavelength range [{wavetau_min}, {wavetau_max}] does not fully cover "
                        f"the calculation wavelength range [{wavecalc_min}, {wavecalc_max}] "
                        )


#END OF FORWARD MODEL CLASS

###############################################################################################
################################ EXTRA FUNCTIONS ##############################################
###############################################################################################
###############################################################################################


###############################################################################################
#@jit(nopython=True)
def map2pro(dSPECIN,NWAVE,NVMR,NDUST,NPRO,NPATH,NLAYIN,LAYINC,DTE,DAM,DCO,INCPAR=[-1],DAM_T=None,DCO_T=None,DCO_M=None,DMDQ=None,DAM_M=None,DTE_M=None,DSPEC_DELH=None,DLNDELH_T=None,DLNDELH_M=None,DSPEC_PRESS=None,DLNP_T=None,DLNP_M=None):
    
    """
        FUNCTION NAME : map2pro()
        
        DESCRIPTION : This function maps the analytical gradients defined with respect to the Layers
                      onto the input atmospheric levels defined in Atmosphere
        
        INPUTS :
        
            dSPECIN(NWAVE,NVMR+2+NDUST,NLAYIN,NPATH) :: Rate of change of output spectrum with respect to layer
                                                         properties along the path
            NWAVE :: Number of spectral points
            NVMR :: Number of gases in reference atmosphere
            NDUST :: Number of aerosol populations in reference atmosphere
            NPRO :: Number of altitude points in reference atmosphere
            NPATH :: Number of atmospheric paths
            NLAYIN(NPATH) :: Number of layer in each of the paths
            LAYINC(NLAY,NPATH) :: Layers in each path
            DTE(NLAY,NPRO) :: Matrix relating the temperature in each layer to the temperature in the profiles
            DAM(NLAY,NPRO) :: Matrix relating the gas amounts in each layer to the gas VMR in the profiles
            DCO(NLAY,NPRO) :: Matrix relating the dust amounts in each layer to the dust abundance in the profiles
        
        OPTIONAL INPUTS:

            DAM_T(NLAY,NPRO,NVMR) :: Rate of change of the gas amounts in each layer with the temperature in the profiles
            DCO_T(NLAY,NPRO,NDUST) :: Rate of change of the dust amounts in each layer with the temperature in the profiles
            DCO_M(NLAY,NPRO,NDUST) :: Rate of change of the dust amounts in each layer with the molecular weight in the profiles
            DMDQ(NPRO,NVMR) :: Rate of change of the molecular weight with the gas vmrs in the profiles (None if the
                               molecular weight does not depend on them)
            DAM_M(NLAY,NPRO,NVMR), DTE_M(NLAY,NPRO) :: Rate of change of the gas amounts and temperature in each layer with
                               the molecular weight in the profiles (through the hydrostatic heights)
            DSPEC_DELH(NWAVE,NLAYIN,NPATH) :: Rate of change of the spectrum with ln(DELH) of each layer
            DLNDELH_T(NLAY,NPRO), DLNDELH_M(NLAY,NPRO) :: Rate of change of ln(DELH) with the temperature and molecular weight in the profiles
            DSPEC_PRESS(NWAVE,NLAYIN,NPATH) :: Rate of change of the spectrum with ln(PRESS) of each layer
            DLNP_T(NLAY,NPRO), DLNP_M(NLAY,NPRO) :: Rate of change of ln(PRESS) with the temperature and molecular weight in the profiles
        
        OUTPUTS :
        
            dSPECOUT(NWAVE,NVMR+2+NDUST,NPRO,NPATH) :: Rate of change of output spectrum with respect to the
                                                        atmospheric profile parameters
        
        CALLING SEQUENCE:
        
            dSPECOUT = map2pro(dSPECIN,NWAVE,NVMR,NDUST,NPRO,NPATH,NLAYIN,LAYINC,DTE,DAM,DCO)
        
        MODIFICATION HISTORY : Juan Alday (25/07/2021)
        
    """

    DAMx = DAM[LAYINC,:] #NLAYIN,NPATH,NPRO
    DCOx = DCO[LAYINC,:]
    DTEx = DTE[LAYINC,:]

    dSPECOUT = np.zeros((NWAVE,NVMR+2+NDUST,NPRO,NPATH))

    if INCPAR[0]!=-1:
        NPARAM = len(INCPAR)
    else:
        NPARAM = NVMR+2+NDUST
        INCPAR = range(NPARAM)

    def contract(dS, D):
        """sum over the parameters k and layers l of dS[w,k,l] D[l,p,k], as one matrix product"""
        NK = dS.shape[1]
        return dS.reshape(NWAVE, -1) @ np.transpose(D, (2, 0, 1)).reshape(NK*D.shape[0], NPRO)

    for ipath in range(NPATH):
        lay = LAYINC[:,ipath]

        #Terms shared by several rows: the layer properties change with temperature (gas and dust amounts at fixed
        #heights, and everything through the hydrostatic heights) and with the molecular weight (dust amounts in
        #particles per gram of atm, and the hydrostatic heights), which depends on the vmrs
        dTEXTRA = np.zeros((NWAVE,NPRO))
        if DAM_T is not None:
            dTEXTRA += contract(dSPECIN[:,0:NVMR,:,ipath], DAM_T[lay,:,:])
        if DCO_T is not None and NDUST > 0:
            dTEXTRA += contract(dSPECIN[:,NVMR+1:NVMR+1+NDUST,:,ipath], DCO_T[lay,:,:])
        if DSPEC_DELH is not None and DLNDELH_T is not None:
            dTEXTRA += DSPEC_DELH[:,:,ipath] @ DLNDELH_T[lay,:]
        if DSPEC_PRESS is not None and DLNP_T is not None:
            dTEXTRA += DSPEC_PRESS[:,:,ipath] @ DLNP_T[lay,:]
        dMOL = None
        if DMDQ is not None:
            dMOL = np.zeros((NWAVE,NPRO))
            if DCO_M is not None and NDUST > 0:
                dMOL += contract(dSPECIN[:,NVMR+1:NVMR+1+NDUST,:,ipath], DCO_M[lay,:,:])
            if DAM_M is not None:
                dMOL += contract(dSPECIN[:,0:NVMR,:,ipath], DAM_M[lay,:,:])
            if DTE_M is not None:
                dMOL += dSPECIN[:,NVMR,:,ipath] @ DTE_M[lay,:]
            if DSPEC_DELH is not None and DLNDELH_M is not None:
                dMOL += DSPEC_DELH[:,:,ipath] @ DLNDELH_M[lay,:]
            if DSPEC_PRESS is not None and DLNP_M is not None:
                dMOL += DSPEC_PRESS[:,:,ipath] @ DLNP_M[lay,:]

        for iparam in range(NPARAM):

            if INCPAR[iparam]<=NVMR-1: #Gas gradients
                dSPECOUT1 = np.tensordot(dSPECIN[:,INCPAR[iparam],:,ipath], DAMx[:,ipath,:], axes=(1,0))
                if dMOL is not None:
                    dSPECOUT1 = dSPECOUT1 + dMOL * DMDQ[None,:,INCPAR[iparam]]
            elif INCPAR[iparam]<=NVMR: #Temperature gradients
                dSPECOUT1 = np.tensordot(dSPECIN[:,INCPAR[iparam],:,ipath], DTEx[:,ipath,:], axes=(1,0)) + dTEXTRA
            elif( (INCPAR[iparam]>NVMR) & (INCPAR[iparam]<=NVMR+NDUST) ): #Dust gradient
                dSPECOUT1 = np.tensordot(dSPECIN[:,INCPAR[iparam],:,ipath], DCOx[:,ipath,:], axes=(1,0))
            elif INCPAR[iparam]==NVMR+NDUST+1: #ParaH gradient
                dSPECOUT[:,INCPAR[iparam],:,ipath] = 0.0  #Needs to be included

            dSPECOUT[:,INCPAR[iparam],:,ipath] = dSPECOUT1[:,:]

    return dSPECOUT

###############################################################################################
#@jit(nopython=True)
def map2xvec(dSPECIN,NWAVE,NVMR,NDUST,NPRO,NPATH,NX,xmap):
    
    """
        FUNCTION NAME : map2xvec()
        
        DESCRIPTION : This function maps the analytical gradients defined with respect to the Layers
                      onto the input atmospheric levels defined in Atmosphere
        
        INPUTS :
        
            dSPECIN(NWAVE,NVMR+2+NDUST,NPRO,NPATH) :: Rate of change of output spectrum with respect to profiles
            NWAVE :: Number of spectral points
            NVMR :: Number of gases in reference atmosphere
            NDUST :: Number of aerosol populations in reference atmosphere
            NPRO :: Number of altitude points in reference atmosphere
            NPATH :: Number of atmospheric paths
            NX :: Number of elements in state vector
            XMAP(NX,NVMR+2+NDUST,NPRO) :: Matrix relating the gradients in the profiles to the elemenents in state vector

        
        OPTIONAL INPUTS: none
        
        OUTPUTS :
        
            dSPECOUT(NWAVE,NPATH,NX) :: Rate of change of output spectrum with respect to the elements in the state vector
        
        CALLING SEQUENCE:
        
            dSPECOUT = map2xvec(dSPECIN,NWAVE,NVMR,NDUST,NPRO,NPATH,NX,self.renormalise_dust_xmap(xmap))
        
        MODIFICATION HISTORY : Juan Alday (25/07/2021)
        
    """

    #Mapping the gradients to the elements in the state vector
    dSPECOUT = np.tensordot(dSPECIN, xmap, axes=([1,2],[1,2])) #NWAVE,NPATH,NX

    return dSPECOUT


###############################################################################################
def calc_spectrum_location(iLOCATION,Atmosphere,Surface,Measurement,Scatter,Spectroscopy,CIA,Stellar,Variables,Layer):
    """

    Subroutine to calculate a forward model in a given location of the planet (as defined in Atmosphere and Surface)
    This function is made for being used in parallel. For normal use, please see calc_spectrum_location() 

    Inputs
    ________

    iLOCATION :: Integer indicating the location to be used in the Atmosphere and Surface classes
    Variables :: Python class defining the parameterisations and state vector
    Measurement :: Python class defining the measurements
    Atmosphere :: Python class defining the reference atmosphere
    Spectroscopy :: Python class defining the parameters required for the spectroscopic calculations
    Scatter :: Python class defining the parameters required for scattering calculations
    Stellar :: Python class defining the stellar spectrum
    Surface :: Python class defining the surface
    CIA :: Python class defining the Collision-Induced-Absorption cross-sections
    Layer :: Python class defining the layering scheme to be applied in the calculations 

    Outputs
    ________

    RANS(NMU,NMU) :: Combined diffuse reflection operator
    TANS(NMU,NMU) :: Combined diffuse transmission operator
    JANS(NMU,1) :: Combined diffuse source function

    """
    
    from copy import copy
    
    runname = 'dummy'
    FM = ForwardModel_0(runname=runname, Atmosphere=Atmosphere,Surface=Surface,Measurement=Measurement,Spectroscopy=Spectroscopy,Stellar=Stellar,Scatter=Scatter,CIA=CIA,Layer=Layer,Variables=Variables)
    
    #Calculating a forward model for each LOCATION on the planet
    FM.MeasurementX = copy(FM.Measurement)
    #FM.Measurement = None
    FM.AtmosphereX = copy(FM.Atmosphere)
    #FM.Atmosphere = None
    FM.ScatterX = copy(FM.Scatter)
    FM.Scatter = None
    FM.StellarX = copy(FM.Stellar)
    FM.Stellar = None
    FM.SurfaceX = copy(FM.Surface)
    #FM.Surface = None
    FM.SpectroscopyX = copy(FM.Spectroscopy)
    FM.Spectroscopy = None
    FM.LayerX = copy(FM.Layer)
    FM.Layer = None
    FM.CIAX = copy(FM.CIA)
    FM.CIA = None
    #flagh2p = False
        
    #Updating the forward model in all locations according to state vector
    _lgr.info('calling subprofretg')
    FM.subprofretg() # xmap
    _lgr.info('subprofretg is done')
        
    #Selecting only one measurement specific for the desired location
    isel = np.where((FM.MeasurementX.FLAT==FM.AtmosphereX.LATITUDE[iLOCATION]) & (FM.MeasurementX.FLON==FM.AtmosphereX.LONGITUDE[iLOCATION]))
    IGEOM = isel[0][0]
    IAV = isel[1][0]
    
    _lgr.info('selecting measurement')
    FM.select_Measurement(IGEOM,IAV)
    FM.Measurement = None
        
    #Updating the required parameters based on the current geometry
    FM.ScatterX.SOL_ANG = FM.MeasurementX.SOL_ANG[0,0]
    FM.ScatterX.EMISS_ANG = FM.MeasurementX.EMISS_ANG[0,0]
    FM.ScatterX.AZI_ANG = FM.MeasurementX.AZI_ANG[0,0]
    
    #Selecting only one specific location in the Atmosphere and Surface
    _lgr.info('selecting location on Atmosphere and Surface')
    FM.select_location(iLOCATION)
    FM.Atmosphere = None
    FM.Surface = None
    
    
    #Calculating the path for this particular measurement and location
    _lgr.info('calculating path')
    FM.calc_path()
    
    #Calling CIRSrad to perform radiative transfer calculations
    _lgr.info('calculating forward model')
    SPEC = FM.CIRSrad() #()
     
    return SPEC[:,0]



###############################################################################################
############################ RAYLEIGH SCATTERING ROUTINES #####################################
###############################################################################################
###############################################################################################

@jit(nopython=True)
def calc_tau_rayleighj(ISPACE,WAVEC,TOTAM):
    """
    Function to calculate the Rayleigh scattering opacity in each atmospheric layer,
    for Gas Giant atmospheres using data from Allen (1976) Astrophysical Quantities

    Inputs
    ________

    ISPACE :: Flag indicating the spectral units (0) Wavenumber in cm-1 (1) Wavelegnth (um)
    WAVEC(NWAVE) :: Wavenumber (cm-1) or wavelength array (um)
    TOTAM(NLAY) :: Atmospheric column density in each layer (m-2)

    Outputs
    ________

    TAURAY(NWAVE,NLAY) :: Rayleigh scattering opacity in each layer
    dTAURAY(NWAVE,NLAY) :: Rate of change of Rayleigh scattering opacity in each layer

    """

    AH2=13.58E-5
    BH2 = 7.52E-3
    AHe= 3.48E-5
    BHe = 2.30E-3
    fH2 = 0.864
    k = 1.37971e-23
    P0=1.01325e5
    T0=273.15
    
    NWAVE = len(WAVEC)
    NLAY = len(TOTAM)

    if ISPACE==WaveUnitEnum.Wavenumber_cm:
        LAMBDA = 1./WAVEC * cm_to_m  #Wavelength in metres
        x = 1.0/(LAMBDA * 1.0e6)
    elif ISPACE==WaveUnitEnum.Wavelength_um:
        LAMBDA = WAVEC * 1.0e-6 #Wavelength in metres
        x = 1.0/(LAMBDA*1.0e6)
    else:
        raise NotImplementedError('calc_tau_rayleigh :: Unknown value for ISPACE')

    nH2 = AH2*(1.0+BH2*x*x)
    nHe = AHe*(1.0+BHe*x*x)

    #calculate the Jupiter air's refractive index at STP (Actually n-1)
    nAir = fH2*nH2 + (1-fH2)*nHe

    #H2,He Seem pretty isotropic to me?...Hence delta = 0.
    #Penndorf (1957) quotes delta=0.0221 for H2 and 0.025 for He.
    #(From Amundsen's thesis. Amundsen assumes delta=0.02 for H2-He atmospheres
    delta = 0.0
    temp = 32*(np.pi**3.)*nAir**2.
    N0 = P0/(k*T0)

    x = N0*LAMBDA*LAMBDA
    faniso = (6.0+3.0*delta)/(6.0 - 7.0*delta)

    #Calculating the scattering cross sections in m2
    k_rayleighj = temp*faniso/(3.*(x**2)) #(NWAVE)

    #Calculating the Rayleigh opacities in each layer
    tau_ray = np.zeros((NWAVE,NLAY))
    dtau_ray = np.zeros((NWAVE,NLAY))
    for iwave in range(NWAVE):
        for ilay in range(NLAY):
            tau_ray[iwave,ilay] = k_rayleighj[iwave] * TOTAM[ilay] #(NWAVE,NLAY) 
            dtau_ray[iwave,ilay] = k_rayleighj[iwave] #dTAURAY/dTOTAM (m2)

    return tau_ray,dtau_ray

###############################################################################################

@jit(nopython=True)
def calc_tau_rayleighv(ISPACE,WAVEC,TOTAM):
    """
    Function to calculate the Rayleigh scattering opacity in each atmospheric layer,
    for CO2-dominated atmospheres using data from Allen (1976) Astrophysical Quantities

    Inputs
    ________

    ISPACE :: Flag indicating the spectral units (0) Wavenumber in cm-1 (1) Wavelegnth (um)
    WAVEC(NWAVE) :: Wavenumber (cm-1) or wavelength array (um)
    TOTAM(NLAY) :: Atmospheric column density in each layer (m-2)

    Outputs
    ________

    TAURAY(NWAVE,NLAY) :: Rayleigh scattering opacity in each layer
    dTAURAY(NWAVE,NLAY) :: Rate of change of Rayleigh scattering opacity in each layer

    """

    NWAVE = len(WAVEC)
    NLAY = len(TOTAM)

    if ISPACE==WaveUnitEnum.Wavenumber_cm:
        LAMBDA = 1./WAVEC * cm_to_um  #Wavelength in microns
        #x = 1.0/(LAMBDA*1.0e6)
    elif ISPACE == WaveUnitEnum.Wavelength_um:
        LAMBDA = WAVEC #Wavelength in microns
    else:
        raise NotImplementedError('calc_tau_rayleighv :: Unknown value for ISPACE')

    C = 8.8e-28   #provided by B. Bezard

    #Calculating the scattering cross sections in m2
    k_rayleighv = C/LAMBDA**4. * cm2_to_m2 #(NWAVE)
    
    #Calculating the Rayleigh opacities in each layer
    tau_ray = np.zeros((NWAVE,NLAY))
    dtau_ray = np.zeros((NWAVE,NLAY))
    for iwave in range(NWAVE):
        for ilay in range(NLAY):
            tau_ray[iwave,ilay] = k_rayleighv[iwave] * TOTAM[ilay] #(NWAVE,NLAY) 
            dtau_ray[iwave,ilay] = k_rayleighv[iwave] #dTAURAY/dTOTAM (m2)

    return tau_ray,dtau_ray

###############################################################################################

@jit(nopython=True)
def calc_tau_rayleighv2(ISPACE,WAVEC,TOTAM):
    """
    Function to calculate the Rayleigh scattering opacity in each atmospheric layer,
    for CO2-dominated atmospheres using Ityaksov, Linnartz, Ubachs 2008, 
    Chemical Physics Letters, 462, 31-34

    Inputs
    ________

    ISPACE :: Flag indicating the spectral units (0) Wavenumber in cm-1 (1) Wavelegnth (um)
    WAVEC(NWAVE) :: Wavenumber (cm-1) or wavelength array (um)
    TOTAM(NLAY) :: Atmospheric column density in each layer (m-2)

    Outputs
    ________

    TAURAY(NWAVE,NLAY) :: Rayleigh scattering opacity in each layer
    dTAURAY(NWAVE,NLAY) :: Rate of change of Rayleigh scattering opacity in each layer

    """

    NWAVE = len(WAVEC)
    NLAY = len(TOTAM)

    if ISPACE==WaveUnitEnum.Wavenumber_cm:
        LAMBDA = 1./WAVEC * cm_to_um  #Wavelength in microns
        #x = 1.0/(LAMBDA*1.0e6)
    elif ISPACE == WaveUnitEnum.Wavelength_um:
        LAMBDA = WAVEC #Wavelength in microns
    else:
        raise NotImplementedError('calc_tau_rayleighv2 :: Unknown value for ISPACE')

    #dens = 1.01325d6 / (288.15 * 1.3803e-16)
    dens = 2.5475605e+19

    #wave in microns -> cm
    lam = LAMBDA*um_to_cm

    #King factor (taken from Ityaksov et al.)
    f_king = 1.14 + (25.3e-12)/(lam*lam)

    nu2 = 1./lam/lam
    term1 = 5799.3 / (16.618e9-nu2) + 120.05/(7.9609e9-nu2) + 5.3334 / (5.6306e9-nu2) + 4.3244 / (4.6020e9-nu2) + 1.218e-5 / (5.84745e6 - nu2)
    
    #refractive index
    n = 1.0 + 1.1427e3*term1

    factor1 = ( (n*n-1)/(n*n+2.0) )**2.

    k_rayleighv = (24.*np.pi**3./lam**4./dens**2.) * factor1 * f_king  #cm2
    k_rayleighv = k_rayleighv * cm2_to_m2

    #Calculating the Rayleigh opacities in each layer
    tau_ray = np.zeros((NWAVE,NLAY))
    dtau_ray = np.zeros((NWAVE,NLAY))
    for iwave in range(NWAVE):
        for ilay in range(NLAY):
            tau_ray[iwave,ilay] = k_rayleighv[iwave] * TOTAM[ilay] #(NWAVE,NLAY) 
            dtau_ray[iwave,ilay] = k_rayleighv[iwave] #dTAURAY/dTOTAM (m2)

    return tau_ray,dtau_ray

###############################################################################################

@jit(nopython=True)
def calc_tau_rayleighls(ISPACE,WAVEC,ID,ISO,VMR,TOTAM):
    """
    Function to calculate the Rayleigh scattering opacity in each atmospheric layer,
    for Jovian air using the code from Larry Sromovsky. Computes Rayleigh scattering 
    cross section per molecule considering only H2, He, CH4, and NH3 with only NH3 expressed
    as a volume mixing ratio

    Inputs
    ________

    ISPACE :: Flag indicating the spectral units (0) Wavenumber in cm-1 (1) Wavelegnth (um)
    WAVEC(NWAVE) :: Wavenumber (cm-1) or wavelength array (um)
    ID(NGAS) :: Radtran ID of each atmospheric gas
    ISO(NGAS) :: Radtran ID of each isotope
    VMR(NLAY,NGAS) :: Volume mixing ratio of each gas in each atmospheric layer
    TOTAM(NLAY) :: Atmospheric column density in each layer (m-2)

    Outputs
    ________

    TAURAY(NWAVE,NLAY) :: Rayleigh scattering opacity in each layer
    dTAURAY(NWAVE,NLAY) :: Rate of change of Rayleigh scattering opacity in each layer

    """
    
    #Calculating the fractions of He and CH4 wrt to H2
    NVMR = VMR.shape[1]
    NLAY = VMR.shape[0]
    NWAVE = len(WAVEC)

    #Finding the location of H2, He, CH4 and NH3 in the atmosphere    
    ih2 = -1
    inh3 = -1
    ihe = -1
    ich4 = -1
    
    fh2 = np.zeros(NLAY)
    fhe = np.zeros(NLAY)
    fch4 = np.zeros(NLAY)
    fnh3 = np.zeros(NLAY)
    for j in range(NVMR):
        
        if ID[j]==39:  #H2
            if((ISO[j]==0) or (ISO[j]==1)):
                ih2 = j
                fh2[:] = VMR[:,ih2]
        elif ID[j]==40:  #He
            if((ISO[j]==0) or (ISO[j]==1)):
                ihe = j
                fhe[:] = VMR[:,ihe]
        elif ID[j]==6:  #CH4
            if((ISO[j]==0) or (ISO[j]==1)):
                ich4 = j
                fch4[:] = VMR[:,ich4]
        elif ID[j]==11:  #NH3
            if((ISO[j]==0) or (ISO[j]==1)):
                inh3 = j
                fnh3[:] = VMR[:,inh3]
                
    
    fheh2 = np.zeros(NLAY)
    fch4h2 = np.zeros(NLAY)
    inot = np.where(fh2>0.0)
    fheh2[inot] = fhe[inot]/fh2[inot]
    fch4h2[inot] = fch4[inot]/fh2[inot]
        
    #Calculating the relative amounts of H2,CH4,He and NH3 (with the assumption that the sum of these gases provide VMR=1)
    comp = np.zeros((NLAY,4))
    comp[:,0] = (1.0 - fnh3)/(1.0+fheh2+fch4h2)   #H2
    comp[:,1] = fheh2 * comp[:,0]                 #He
    comp[:,2] = fch4h2 * comp[:,0]                #CH4
    comp[:,3] = fnh3[:]                           #NH3
    
    
    if ISPACE==WaveUnitEnum.Wavenumber_cm:
        wl = 1./WAVEC * cm_to_um  #Wavelength in microns
    elif ISPACE == WaveUnitEnum.Wavelength_um:
        wl = WAVEC #Wavelength in microns
    else:
        raise NotImplementedError('calc_tau_rayleighls :: Unknown value for ISPACE')
    
    
    #refractive index equation coefficients from Allen, Astrophys. Quant., p 87 (1964)
    #where n-1=A(1+B/wl^2), where wl is wavelength
    #and n is the refractive index at STP (0C, 1 Atm=1.01325bar)
    
    #used NH3 value as a guess for CH4 which is not listed
    #depol. factors from Penndorf, J. Opt. Soc. of Amer., 47, 176-182 (1957)
    #used Parthasarathy (1951) values from Table II.
    #used CO2 value as a guess for CH4 which is not listed
    
    A = np.array((13.58e-5, 3.48e-5, 37.0e-5, 37.0e-5))  #H2,He,CH4,NH3
    B = np.array((7.52e-3,  2.3e-3, 12.0e-3, 12.0e-3))
    D = np.array((0.0221,   0.025,    .0922, .0922))
    
    #Compute summation over molecule-dependent scattering properties
    #Cross section formula also given in van de Hulst (1957)
    #xc1=0.
    #sumwt=0.
    xc1 = np.zeros((NLAY,NWAVE))
    sumwt = np.zeros(NLAY)
    for j in range(4):
        nr = 1.0 + A[j]*(1.0+B[j]/wl**2.)  #(NWAVE)
        for ilay in range(NLAY):
            xc1[ilay,:] = xc1[ilay,:] + (nr**2.0 - 1.0)**2.0*comp[ilay,j]*(6.0+3.0*D[j])/(6.0-7.0*D[j])
        sumwt[:] = sumwt[:] + comp[:,j]

    fact=8.0*(np.pi**3.0)/(3.0*(wl**4.0)*(igl_rho_n_STP_um**2.0))   #(NWAVE)

    #average cross section in m^2 per molecule 
    k_rayleighls=np.transpose(fact*xc1*um2_to_cm2)/sumwt * cm2_to_m2 #(NWAVE,NLAY)
    
    #Calculating the Rayleigh opacities in each layer
    tau_ray = np.zeros((NWAVE,NLAY))
    dtau_ray = np.zeros((NWAVE,NLAY))

    tau_ray[:,:] = k_rayleighls[:,:] * TOTAM  #(NWAVE,NLAY)
    dtau_ray[:,:] = k_rayleighls[:,:]               #dTAURAY/dTOTAM (m2)

    return tau_ray, dtau_ray


def calc_tau_rayleighls_gas(ISPACE,WAVEC,ID,ISO,VMR,TOTAM):
    """
    Rayleigh scattering opacity for a Jovian atmosphere (as calc_tau_rayleighls) and its rate of change with the
    amount of each gas, taking the total amount TOTAM as the sum of the gas amounts (VMR_g = AMOUNT_g/TOTAM)

        d TAURAY / d AMOUNT_g = k + dk/dVMR_g - sum_m VMR_m dk/dVMR_m

    where k is the average cross section, which depends on the vmrs of H2, He, CH4 and NH3

    Outputs
    ________

    TAURAY(NWAVE,NLAY) :: Rayleigh scattering opacity in each layer
    dTAURAY(NWAVE,NLAY,NGAS) :: Rate of change of the Rayleigh scattering opacity with the amount of each gas (m2)
    """

    tau_ray, k = calc_tau_rayleighls(ISPACE,WAVEC,ID,ISO,VMR,TOTAM)   #k = dTAURAY/dTOTAM, the average cross section

    NLAY, NVMR = VMR.shape
    NWAVE = len(WAVEC)
    ih2 = ihe = ich4 = inh3 = -1
    for j in range(NVMR):
        if ISO[j] in (0, 1):
            if ID[j] == 39:
                ih2 = j
            elif ID[j] == 40:
                ihe = j
            elif ID[j] == 6:
                ich4 = j
            elif ID[j] == 11:
                inh3 = j

    #Fractions of the four gases as in calc_tau_rayleighls: comp = (H2, He, CH4, NH3), with
    #comp_H2 = c0, comp_He = rhe c0, comp_CH4 = rch4 c0, c0 = (1-fnh3)/(1+rhe+rch4), rhe = fhe/fh2, rch4 = fch4/fh2
    f = np.zeros((NLAY, 4))
    for jj, ig in enumerate((ih2, ihe, ich4, inh3)):
        if ig >= 0:
            f[:, jj] = VMR[:, ig]
    dcomp = np.zeros((NLAY, 4, NVMR))      #rate of change of comp with the vmr of each gas
    ok = f[:, 0] > 0.0
    fh2 = np.where(ok, f[:, 0], 1.0)
    rhe = np.where(ok, f[:, 1]/fh2, 0.0)
    rch4 = np.where(ok, f[:, 2]/fh2, 0.0)
    den = 1.0 + rhe + rch4
    c0 = np.where(ok, (1.0 - f[:, 3])/den, 0.0)
    mult = (np.ones(NLAY), rhe, rch4)      #comp_j = mult_j c0 for j = H2, He, CH4
    #derivatives of (rhe, rch4) with respect to the vmrs of H2, He and CH4
    dr = {ih2: (-rhe/fh2, -rch4/fh2), ihe: (1.0/fh2, np.zeros(NLAY)), ich4: (np.zeros(NLAY), 1.0/fh2)}
    for g, (drhe, drch4) in dr.items():
        if g < 0:
            continue
        dc0 = -c0/den*(drhe + drch4)
        dmult = (np.zeros(NLAY), drhe, drch4)
        for j in range(3):
            dcomp[:, j, g] += np.where(ok, dmult[j]*c0 + mult[j]*dc0, 0.0)
    if inh3 >= 0:
        for j in range(3):
            dcomp[:, j, inh3] += np.where(ok, -mult[j]/den, 0.0)
        dcomp[:, 3, inh3] += 1.0

    #Scattering cross section of each of the four gases (as in calc_tau_rayleighls)
    if ISPACE==WaveUnitEnum.Wavenumber_cm:
        wl = 1./WAVEC * cm_to_um
    else:
        wl = WAVEC
    A = np.array((13.58e-5, 3.48e-5, 37.0e-5, 37.0e-5))
    B = np.array((7.52e-3,  2.3e-3, 12.0e-3, 12.0e-3))
    D = np.array((0.0221,   0.025,    .0922, .0922))
    loschpm3 = 2.687e19 / cm3_to_um3
    fact = 8.0*(np.pi**3.0)/(3.0*(wl**4.0)*(loschpm3**2.0)) * um2_to_cm2 * cm2_to_m2
    sigma = np.zeros((4, NWAVE))
    for j in range(4):
        nr = 1.0 + A[j]*(1.0+B[j]/wl**2.)
        sigma[j, :] = fact*(nr**2.0 - 1.0)**2.0*(6.0+3.0*D[j])/(6.0-7.0*D[j])

    #k = sum_j sigma_j comp_j / sum_j comp_j
    comp = np.zeros((NLAY, 4))
    comp[:, 0] = c0
    comp[:, 1] = rhe*c0
    comp[:, 2] = rch4*c0
    comp[:, 3] = f[:, 3]
    sumwt = comp.sum(axis=1)
    xc = comp @ sigma                                                     #(NLAY,NWAVE)
    dxc = np.einsum('jw,ljg->wlg', sigma, dcomp)                          #(NWAVE,NLAY,NVMR)
    dk = dxc/sumwt[None, :, None] - (xc.T/sumwt**2)[:, :, None]*dcomp.sum(axis=1)[None, :, :]

    dtau_ray = k[:, :, None] + dk - np.einsum('wlm,lm->wl', dk, VMR)[:, :, None]
    return tau_ray, dtau_ray


###############################################################################################
###############################################################################################
#K-COEFFICIENT OVERLAP
###############################################################################################
###############################################################################################

@jit(nopython=True)
def k_overlapg(del_g,k_w_g_l_gas,dkdT_w_g_l_gas,amount_layer):
    """
    Combine k distributions of multiple gases given their number densities.

    Parameters
    ----------
    k_w_g_l_gas(NGAS,NG) : ndarray
        K-distributions of the different gases.
        Each row contains a k-distribution defined at NG g-ordinates.
        Unit: cm^2 (per particle)
    amount(NGAS) : ndarray
        Absorber amount of each gas,
        i.e. amount = VMR x layer absorber per area
        Unit: (no. of partiicles) cm^-2
    del_g(NG) : ndarray
        Gauss quadrature weights for the g-ordinates.
        These are the widths of the bins in g-space.

    Returns
    -------
    tau_g(NG) : ndarray
        Opatical path from mixing k-distribution weighted by absorber amounts.
        Unit: dimensionless
    """
    NWAVE, NG, NLAYER, NGAS = k_w_g_l_gas.shape
    tau_w_g_l = np.zeros((NWAVE, NG, NLAYER))
    dk_w_g_l_param = np.zeros((NWAVE, NG, NLAYER,NGAS+1))
    
    if NGAS == 1:
        tau_w_g_l = k_w_g_l_gas[:,:,:,0]*amount_layer[None,None,0,:]
        dk_w_g_l_param[:,:,:,0] = k_w_g_l_gas[:,:,:,0]
        dk_w_g_l_param[:,:,:,1] = dkdT_w_g_l_gas[:,:,:,0]*amount_layer[None,None,0,:]
        
        return tau_w_g_l,dk_w_g_l_param
    
    for iwave in range(NWAVE):
        for ilayer in range(NLAYER):
            amount = amount_layer[:,ilayer]
            k_g_gas = k_w_g_l_gas[iwave,:,ilayer,:]
            dkdT_g_param = dkdT_w_g_l_gas[iwave,:,ilayer,:]
            
            random_weight = np.zeros(NG*NG)
            random_tau = np.zeros(NG*NG)
            random_grad = np.zeros((NG*NG,NGAS+1))
            
            cutoff = 0
            
            tau_g = np.zeros(NG)
            dk_g_param = np.zeros((NG,NGAS+1))
            
            for igas in range(NGAS-1):
                # first pair of gases
                if igas == 0:
                    # if opacity due to first gas is negligible
                    if k_g_gas[:,igas][-1] * amount[igas] <= cutoff:
                        tau_g = k_g_gas[:,igas+1] * amount[igas+1]
                        dk_g_param[:,igas+1] = k_g_gas[:,igas+1]
                        dk_g_param[:,igas+2] = dkdT_g_param[:,igas+1] * amount[igas+1]
                        
                        
                    # if opacity due to second gas is negligible
                    elif k_g_gas[:,igas+1][-1] * amount[igas+1] <= cutoff:
                        tau_g = k_g_gas[:,igas] * amount[igas]
                        dk_g_param[:,igas] = k_g_gas[:,igas]
                        dk_g_param[:,igas+2] = dkdT_g_param[:,igas] * amount[igas]                       
                        
                        
                    # else resort-rebin with random overlap approximation
                    else:
                        iloop = 0
                        for ig in range(NG):
                            for jg in range(NG):
                                random_weight[iloop] = del_g[ig] * del_g[jg]
                                random_tau[iloop] = k_g_gas[ig,igas] * amount[igas] \
                                    + k_g_gas[jg,igas+1] * amount[igas+1]
                                random_grad[iloop,igas] = k_g_gas[ig,igas]
                                random_grad[iloop,igas+1] = k_g_gas[jg,igas+1]
                                random_grad[iloop,igas+2] = dkdT_g_param[ig,igas]*amount[igas]+\
                                                            dkdT_g_param[jg,igas+1]*amount[igas+1]
                                iloop = iloop + 1
                                
                                
                        tau_g,dk_g_param = rankg(random_weight,random_tau,del_g,random_grad,igas+3)
                # subsequent gases, add amount*k to previous summed k
                
                else:
                    # if opacity due to next gas is negligible
                    if k_g_gas[:,igas+1][-1] * amount[igas+1] <= cutoff:
                        dk_g_param[:,igas+2] = dk_g_param[:,igas+1]
                        dk_g_param[:,igas+1] *= 0
                    # if opacity due to previous gases is negligible
                    elif tau_g[-1] <= cutoff:
                        tau_g = k_g_gas[:,igas+1] * amount[igas+1]
                        dk_g_param[:,igas+1] = k_g_gas[:,igas+1]
                        dk_g_param[:,igas+2] = dkdT_g_param[:,igas+1] * amount[igas+1]
                    # else resort-rebin with random overlap approximation
                    else:
                        iloop = 0
                        for ig in range(NG):
                            for jg in range(NG):
                                random_weight[iloop] = del_g[ig] * del_g[jg]
                                random_tau[iloop] = tau_g[ig] + k_g_gas[jg,igas+1] * amount[igas+1]
                                
                                random_grad[iloop,:igas+1] = dk_g_param[ig,:igas+1]
                                random_grad[iloop,igas+1] = k_g_gas[jg,igas+1]
                                random_grad[iloop,igas+2] = dk_g_param[ig,igas+1]+\
                                                            dkdT_g_param[jg,igas+1]*amount[igas+1]
                                
                                
                                iloop = iloop + 1
                        tau_g,dk_g_param = rankg(random_weight,random_tau,del_g,random_grad,igas+3)
            tau_w_g_l[iwave,:,ilayer] = tau_g
            dk_w_g_l_param[iwave,:,ilayer,:] = dk_g_param
                        
    return tau_w_g_l, dk_w_g_l_param

@jit(nopython=True)
def rankg(weight, cont, del_g, grad, n):
    """
    Combine the randomly overlapped k distributions of two gases into a single
    k distribution.

    Parameters
    ----------
    weight(NG) : ndarray
        Weights of points in the random k-dist
    cont(NG) : ndarray
        Random k-coeffs in the k-dist.
    del_g(NG) : ndarray
        Required weights of final k-dist.
    grad(NG, NPARAM) : ndarray

    Returns
    -------
    k_g(NG) : ndarray
        Combined k-dist.
        Unit: cm^2 (per particle)
    """
    ng = len(del_g)
    nloop = len(weight.flatten())
    nparam = grad.shape[1]
    # sum delta gs to get cumulative g ordinate
    g_ord = np.zeros(ng+1)
    g_ord[1:] = np.cumsum(del_g)
    g_ord[ng] = 1
    
    # Sort random k-coeffs into ascending order. Integer array ico records
    # which swaps have been made so that we can also re-order the weights.
    ico = np.argsort(cont)
    cont = cont[ico]
    weight = weight[ico] # sort weights accordingly
    grad = grad[ico,:]
    gdist = np.cumsum(weight)
    k_g = np.zeros(ng)
    dkdq = np.zeros((ng,nparam))
    ig = 0
    sum1 = 0.0
    cont_weight = cont * weight
    grad_weight = grad * weight[:,None]
    for iloop in range(nloop):
        if gdist[iloop] < g_ord[ig+1] and ig < ng:
            k_g[ig] = k_g[ig] + cont_weight[iloop]
            dkdq[ig,:n] += grad_weight[iloop,:n]
            
            sum1 = sum1 + weight[iloop]
        else:
            frac = (g_ord[ig+1] - gdist[iloop-1])/(gdist[iloop]-gdist[iloop-1])
            k_g[ig] = k_g[ig] + frac*cont_weight[iloop]
            dkdq[ig,:n] += frac * grad_weight[iloop,:n]
                
            sum1 = sum1 + frac * weight[iloop]
            k_g[ig] = k_g[ig]/sum1
            dkdq[ig,:n] = dkdq[ig,:n]/sum1
                
            ig = ig + 1
            if ig < ng:
                sum1 = (1.0-frac)*weight[iloop]
                k_g[ig] = (1.0-frac)*cont_weight[iloop]
                dkdq[ig,:n] = (1.0-frac)* grad_weight[iloop,:n]
                    
    if ig == ng-1:
        k_g[ig] = k_g[ig]/sum1
        dkdq[ig,:n] = dkdq[ig,:n]/sum1
    return k_g, dkdq


@jit(nopython=True)
def k_overlap(del_g,k_w_g_l_gas,amount_layer):
    """
    Combine k distributions of multiple gases given their number densities.

    Parameters
    ----------
    k_w_g_l_gas(NGAS,NG) : ndarray
        K-distributions of the different gases.
        Each row contains a k-distribution defined at NG g-ordinates.
        Unit: cm^2 (per particle)
    amount(NGAS) : ndarray
        Absorber amount of each gas,
        i.e. amount = VMR x layer absorber per area
        Unit: (no. of partiicles) cm^-2
    del_g(NG) : ndarray
        Gauss quadrature weights for the g-ordinates.
        These are the widths of the bins in g-space.

    Returns
    -------
    tau_g(NG) : ndarray
        Opatical path from mixing k-distribution weighted by absorber amounts.
        Unit: dimensionless
    """
    NWAVE, NG, NLAYER, NGAS = k_w_g_l_gas.shape
    tau_w_g_l = np.zeros((NWAVE, NG, NLAYER))
    if NGAS == 1:
        tau_w_g_l = k_w_g_l_gas[:,:,:,0]*amount_layer[None,None,0,:]
        return tau_w_g_l
    
    for iwave in range(NWAVE):
        for ilayer in range(NLAYER):
            amount = amount_layer[:,ilayer]
            k_g_gas = k_w_g_l_gas[iwave,:,ilayer,:]
            
            random_weight = np.zeros(NG*NG)
            random_tau = np.zeros(NG*NG)
            cutoff = 0
            
            tau_g = np.zeros(NG)
            
            for igas in range(NGAS-1):
                # first pair of gases
                if igas == 0:
                    # if opacity due to first gas is negligible
                    if k_g_gas[:,igas][-1] * amount[igas] <= cutoff:
                        tau_g = k_g_gas[:,igas+1] * amount[igas+1]
                        
                    # if opacity due to second gas is negligible
                    elif k_g_gas[:,igas+1][-1] * amount[igas+1] <= cutoff:
                        tau_g = k_g_gas[:,igas] * amount[igas]
                        
                    # else resort-rebin with random overlap approximation
                    else:
                        iloop = 0
                        for ig in range(NG):
                            for jg in range(NG):
                                random_weight[iloop] = del_g[ig] * del_g[jg]
                                random_tau[iloop] = k_g_gas[ig,igas] * amount[igas] \
                                    + k_g_gas[jg,igas+1] * amount[igas+1]
                                iloop = iloop + 1
                                
                                
                        tau_g = rank(random_weight,random_tau,del_g)
                # subsequent gases, add amount*k to previous summed k
                
                else:
                    # if opacity due to next gas is negligible
                    if k_g_gas[:,igas+1][-1] * amount[igas+1] <= cutoff:
                        pass
                    # if opacity due to previous gases is negligible
                    elif tau_g[-1] <= cutoff:
                        tau_g = k_g_gas[:,igas+1] * amount[igas+1]
                    # else resort-rebin with random overlap approximation
                    else:
                        iloop = 0
                        for ig in range(NG):
                            for jg in range(NG):
                                random_weight[iloop] = del_g[ig] * del_g[jg]
                                random_tau[iloop] = tau_g[ig] + k_g_gas[jg,igas+1] * amount[igas+1]
                                
                                iloop = iloop + 1
                        tau_g = rank(random_weight,random_tau,del_g)
            tau_w_g_l[iwave,:,ilayer] = tau_g
                        
    return tau_w_g_l

@jit(nopython=True)
def rank(weight, cont, del_g):
    """
    Combine the randomly overlapped k distributions of two gases into a single
    k distribution.

    Parameters
    ----------
    weight(NG) : ndarray
        Weights of points in the random k-dist
    cont(NG) : ndarray
        Random k-coeffs in the k-dist.
    del_g(NG) : ndarray
        Required weights of final k-dist.

    Returns
    -------
    k_g(NG) : ndarray
        Combined k-dist.
        Unit: cm^2 (per particle)
    """
    ng = len(del_g)
    nloop = len(weight.flatten())
    # sum delta gs to get cumulative g ordinate
    g_ord = np.zeros(ng+1)
    g_ord[1:] = np.cumsum(del_g)
    g_ord[ng] = 1
    
    # Sort random k-coeffs into ascending order. Integer array ico records
    # which swaps have been made so that we can also re-order the weights.
    ico = np.argsort(cont)
    cont = cont[ico]
    weight = weight[ico] # sort weights accordingly
    gdist = np.cumsum(weight)
    k_g = np.zeros(ng)
    ig = 0
    sum1 = 0.0
    cont_weight = cont * weight
    for iloop in range(nloop):
        if gdist[iloop] < g_ord[ig+1] and ig < ng:
            k_g[ig] = k_g[ig] + cont_weight[iloop]
            sum1 = sum1 + weight[iloop]
        else:
            frac = (g_ord[ig+1] - gdist[iloop-1])/(gdist[iloop]-gdist[iloop-1])
            k_g[ig] = k_g[ig] + frac*cont_weight[iloop]
                
            sum1 = sum1 + frac * weight[iloop]
            k_g[ig] = k_g[ig]/sum1
                
            ig = ig + 1
            if ig < ng:
                sum1 = (1.0-frac)*weight[iloop]
                k_g[ig] = (1.0-frac)*cont_weight[iloop]
                    
    if ig == ng-1:
        k_g[ig] = k_g[ig]/sum1
    return k_g


###############################################################################################
###############################################################################################
#THERMAL EMISSION
###############################################################################################
###############################################################################################

###############################################################################################
@jit(nopython=True)
def planck(ispace,wave,temp):


    """
    FUNCTION NAME : planck()

    DESCRIPTION : Function to calculate the blackbody radiation given by the Planck function

    INPUTS : 

        ispace :: Flag indicating the spectral units
                  (0) Wavenumber (cm-1)
                  (1) Wavelength (um)
        wave(nwave) :: Wavelength or wavenumber array
        temp(ntemp) :: Temperature of the blackbody (K)

    OPTIONAL INPUTS:  none

    OUTPUTS : 

	    bb(nwave,ntemp) :: Planck function (W cm-2 sr-1 (cm-1)-1 or W cm-2 sr-1 um-1)
 
    CALLING SEQUENCE:

	    bb = planck(ispace,wave,temp)
 
    MODIFICATION HISTORY : Juan Alday (29/07/2021)

    """

    c1 = 1.1911e-12
    c2 = 1.439 
    if ispace==0:
        y = wave
        a = c1 * (y**3.)
    elif ispace==1:
        y = 1.0e4/wave
        a = c1 * (y**5.) / 1.0e4

    tmp = c2 * y / temp
    b = np.exp(tmp) - 1
    bb = a/b

    return bb

###############################################################################################
@jit(nopython=True)
def planckg(ispace,wave,temp):


    """
    FUNCTION NAME : planckg()

    DESCRIPTION : Function to calculate the blackbody radiation given by the Planck function
                    as well as its derivative with respect to temperature

    INPUTS : 

        ispace :: Flag indicating the spectral units
                  (0) Wavenumber (cm-1)
                  (1) Wavelength (um)
        wave(nwave) :: Wavelength or wavenumber array
        temp :: Temperature of the blackbody (K)

    OPTIONAL INPUTS:  none

    OUTPUTS : 

	    bb(nwave) :: Planck function (W cm-2 sr-1 (cm-1)-1 or W cm-2 sr-1 um-1)
        dBdT(nwave) :: Temperature gradient (W cm-2 sr-1 (cm-1)-1 or W cm-2 sr-1 um-1)/K
 
    CALLING SEQUENCE:

	    bb,dBdT = planckg(ispace,wave,temp)
 
    MODIFICATION HISTORY : Juan Alday (29/07/2021)

    """

    c1 = 1.1911e-12
    c2 = 1.439 
    if ispace==0:
        y = wave
        a = c1 * (y**3.)
        ap = c1 * c2 * (y**4.)/temp**2.
    elif ispace==1:
        y = 1.0e4/wave
        a = c1 * (y**5.) / 1.0e4
        ap = c1 * c2 * (y**6.) / 1.0e4 / temp**2.

    tmp = c2 * y / temp
    b = np.exp(tmp) - 1
    bb = a/b

    tmpp = c2 * y / temp
    bp = (np.exp(tmp) - 1.)**2.
    tp = np.exp(tmpp) * ap
    dBdT = tp/bp

    return bb,dBdT


###############################################################################################
@jit(nopython=True)
def calc_thermal_emission_spectrum(ISPACE,WAVE,TAUTOT_PATH,EMITOT_PATH,TEMP,PRESS,TSURF,EMISSIVITY,SOLFLUX,REFLECTANCE,SOL_ANG,EMISS_ANG):


    """
    FUNCTION NAME : thermal_emission()

    DESCRIPTION : Function to calculate the spectrum considering only thermal emission from 
                  the surface and atmosphere (no scattering and no solar component)

    INPUTS : 

        ISPACE :: Flag indicating the spectral units (0 - Wavenumber in cm-1 ; 1 - Wavelength in um)
        WAVE(NWAVE) :: Wavenumber of wavelength array
        TAUTOT_PATH(NWAVE,NG,NLAYIN) :: Total optical depth along the line-of-sight in each layer and wavelength
        EMITOT_PATH(NWAVE,NLAYIN) :: Total emitted radiance along the line-of-sight in each layer and wavelength (W cm-2 sr-1 um-1 or W cm-2 sr-1 (cm-1)-1)
        TEMP(NLAYIN) :: Temperature of each layer along the path (K)
        PRESS(NLAYIN) :: Pressure of each layer along the path (Pa)
        TSURF :: Surface temperature (K) - If TSURF<0, then the planet is considered not to have surface
        EMISSIVITY(NWAVE) :: Emissivity of the surface
        SOLFLUX(NWAVE) :: Solar flux at the top of the atmosphere (W cm-2 um-1 or W cm-2 (cm-1)-1)
        REFLECTANCE(NWAVE) :: Surface reflectance
        SOL_ANG :: Solar zenith angle
        EMISS_ANG :: Emission angle

    OPTIONAL INPUTS:  none

    OUTPUTS : 

	    SPECOUT(NWAVE,NG) :: Spectrum in W cm-2 sr-1 (cm-1)-1 or W cm-2 sr-1 um-1
 
    CALLING SEQUENCE:

	    SPECOUT = calc_thermal_emission_spectrum(ISPACE,WAVE,TAUTOT_PATH,TEMP,PRESS,TSURF,EMISSIVITY)
 
    MODIFICATION HISTORY : Juan Alday (29/07/2021)

    """
    
    #Getting relevant array sizes
    NWAVE = TAUTOT_PATH.shape[0]
    NG = TAUTOT_PATH.shape[1]
    NLAYIN = TAUTOT_PATH.shape[2]
    
    SPECOUT = np.zeros((NWAVE,NG))  #Output spectrum

    for iwave in range(NWAVE):
        for ig in range(NG):
            
            #Initialising values
            taud = 0.
            trold = 1.
            specg = 0.
            
            #Calculating the atmospheric contribution
            #Looping through each layer along the path
            for j in range(NLAYIN):

                taud += TAUTOT_PATH[iwave,ig,j]
                tr = np.exp(-taud)
                bb = planck(ISPACE,WAVE[iwave],TEMP[j])
                specg += (trold-tr)*bb
                if EMITOT_PATH is not None:
                    specg += EMITOT_PATH[iwave,j] * tr
                trold = tr

            #Calculating surface contribution
            p1 = PRESS[int(NLAYIN/2)-1]
            p2 = PRESS[int(NLAYIN-1)]

            if p2>p1:  #If not limb path, we add the surface contribution

                if TSURF<=0.0: #No surface contribution, getting temperature from bottom of atm
                    radground = planck(ISPACE,WAVE[iwave],TEMP[NLAYIN-1])
                else:
                    bbsurf = planck(ISPACE,WAVE[iwave],TSURF)
                    radground = bbsurf * EMISSIVITY[iwave]

                specg += trold * radground
                
            #Adding the surface reflection in case of downward-looking spectra (assumes plane-parallel atmosphere)
            if EMISS_ANG < 90. and SOL_ANG < 90.:
                refl = REFLECTANCE[iwave]
                solar = SOLFLUX[iwave]
                mu = np.cos(EMISS_ANG/180.*np.pi)
                mu0 = np.cos(SOL_ANG/180.*np.pi)
                specg += trold*np.exp(-taud*mu/mu0)*solar*refl

            SPECOUT[iwave,ig] = specg
            
    return SPECOUT

###############################################################################################
@jit(nopython=True)
def calc_thermal_emission_spectrumg(ISPACE,WAVE,TAUTOT_PATH,dTAUTOT_PATH,NVMR,TEMP,PRESS,TSURF,EMISSIVITY):
    """
    FUNCTION NAME : thermal_emission()
    DESCRIPTION : Function to calculate the spectrum considering only thermal emission from 
                  the surface and atmosphere (no scattering and no solar component)
    INPUTS : 
        ISPACE :: Flag indicating the spectral units (0 - Wavenumber in cm-1 ; 1 - Wavelength in um)
        WAVE(NWAVE) :: Wavenumber of wavelength array
        TAUTOT_PATH(NWAVE,NG,NLAYIN) :: Total optical depth along the line-of-sight in each layer and wavelength
        dTAUTOT_PATH(NWAVE,NG,NVMR+2+NDUST,NLAYIN) :: Derivative of TAUTOT_PATH wrt each of the atmospheric parameters (gases+temperature+dust)
        NVMR :: Number of gases in the atmosphere
        TEMP(NLAYIN) :: Temperature of each layer along the path (K)
        PRESS(NLAYIN) :: Pressure of each layer along the path (Pa)
        TSURF :: Surface temperature (K) - If TSURF<0, then the planet is considered not to have surface
        EMISSIVITY(NWAVE) :: Emissivity of the surface
    OPTIONAL INPUTS:  none
    OUTPUTS : 
	    SPECOUT(NWAVE,NG) :: Spectrum in W cm-2 sr-1 (cm-1)-1 or W cm-2 sr-1 um-1
        dSPECOUT(NWAVE,NG,NVMR+2+NDUST,NLAYIN) :: Gradient of the spectrum wrt each of the atmospheric parameters in each layer
        dTSURF(NWAVE,NG) :: Gradient of the spectrum wrt the surface temperature
    CALLING SEQUENCE:
	    SPECOUT,dSPECOUT,dTSURF = calc_thermal_emission_spectrumg(ISPACE,WAVE,TAUTOT_PATH,dTAUTOT_PATH,NVMR,TEMP,PRESS,TSURF,EMISSIVITY)
    MODIFICATION HISTORY : Juan Alday (29/07/2021)
                           Joe Penn (26/11/2026): gradients from the closed form dS/dtau_m = B_m T_m - R_m (T_m: transmission
                           from the observer to the bottom of layer m, R_m: radiance reaching the observer from below
                           layer m, including the ground), O(NLAYIN) instead of O(NLAYIN**2) per wavelength and g-ordinate
    """
    #Getting relevant array sizes
    NWAVE = TAUTOT_PATH.shape[0]
    NG = TAUTOT_PATH.shape[1]
    NLAYIN = TAUTOT_PATH.shape[2]
    NPAR = dTAUTOT_PATH.shape[2]
    SPECOUT = np.zeros((NWAVE,NG))  #Output spectrum
    dSPECOUT = np.zeros((NWAVE,NG,NPAR,NLAYIN))  #Gradient with respect to each atmospheric parameter in each layer
    dTSURF = np.zeros((NWAVE,NG)) #Gradient with respect to the surface temperature

    #Surface contribution only if the path reaches the bottom of the atmosphere (not a limb path)
    p1 = PRESS[int(NLAYIN/2)-1]
    p2 = PRESS[int(NLAYIN-1)]
    ground = p2>p1

    bb = np.zeros(NLAYIN)
    dbbdT = np.zeros(NLAYIN)
    tr = np.zeros(NLAYIN+1)        #tr[j+1] is the transmission from the observer to the bottom of layer j (tr[0] = 1)
    for iwave in range(NWAVE):
        for j in range(NLAYIN):
            bb[j],dbbdT[j] = planckg(ISPACE,WAVE[iwave],TEMP[j])
        radground = 0.
        dradgrounddT = 0.
        if ground:
            if TSURF<=0.0: #No surface contribution, getting temperature from bottom of atm
                radground,dradgrounddT = planckg(ISPACE,WAVE[iwave],TEMP[NLAYIN-1])
            else:
                bbsurf,dbsurfdT = planckg(ISPACE,WAVE[iwave],TSURF)
                radground = bbsurf * EMISSIVITY[iwave]
                dradgrounddT = dbsurfdT * EMISSIVITY[iwave]
        for ig in range(NG):
            #Spectrum
            tr[0] = 1.
            specg = 0.
            for j in range(NLAYIN):
                tr[j+1] = tr[j] * np.exp(-TAUTOT_PATH[iwave,ig,j])
                specg += (tr[j]-tr[j+1])*bb[j]
            if ground:
                specg += tr[NLAYIN]*radground
            SPECOUT[iwave,ig] = specg

            #Gradients, from the bottom of the path: rbelow is the radiance reaching the observer from below layer j
            rbelow = tr[NLAYIN]*radground if ground else 0.
            for j in range(NLAYIN-1,-1,-1):
                dsdtau = bb[j]*tr[j+1] - rbelow
                for k in range(NPAR):
                    dSPECOUT[iwave,ig,k,j] = dsdtau * dTAUTOT_PATH[iwave,ig,k,j]
                dSPECOUT[iwave,ig,NVMR,j] += (tr[j]-tr[j+1])*dbbdT[j]
                rbelow += (tr[j]-tr[j+1])*bb[j]

            #Temperature of the ground
            if ground:
                if TSURF<=0.0:
                    #The ground radiance is the Planck function at the temperature of the bottom layer
                    dSPECOUT[iwave,ig,NVMR,NLAYIN-1] += tr[NLAYIN] * dradgrounddT
                else:
                    dTSURF[iwave,ig] = tr[NLAYIN] * dradgrounddT
    return SPECOUT,dSPECOUT,dTSURF


###############################################################################################
#@jit(nopython=True)
def calc_singlescatt_plane_spectrum(ISPACE,WAVE,TAUTOT_VERT,TEMP,OMEGA,PHASE,TSURF,EMISSIVITY,BRDF,SOLFLUX,SOL_ANG,EMISS_ANG):
    """Calculate plane-parallel single-scattering radiance.

    ``TAUTOT_VERT`` contains the *vertical* extinction optical depth of each
    layer.  Both the direct solar beam and the emergent beam are attenuated.
    The layer-integrated single-scattering solution is evaluated analytically.
    """
    NWAVE, NG, NLAYIN = TAUTOT_VERT.shape

    mu = np.cos(np.deg2rad(EMISS_ANG))
    mu0 = np.cos(np.deg2rad(SOL_ANG))
    if mu <= 0.0:
        raise ValueError(
            'Plane-parallel single scattering requires EMISS_ANG < 90 degrees'
        )

    SPECOUT = np.zeros((NWAVE, NG))
    sun_visible = mu0 > 0.0

    for iwave in range(NWAVE):
        for ig in range(NG):
            tau_view_above = 0.0
            tau_sun_above = 0.0
            specg = 0.0

            for j in range(NLAYIN):
                dtau = max(TAUTOT_VERT[iwave, ig, j], 0.0)

                trans_view_top = np.exp(-tau_view_above)
                trans_view_bottom = np.exp(-(tau_view_above + dtau / mu))

                # LTE thermal source integrated along the observer's path.
                bb = planck(ISPACE, WAVE[iwave], TEMP[j])
                specg += (trans_view_top - trans_view_bottom) * bb

                if sun_visible and dtau > 0.0:
                    # Exact single-scattering integral for a homogeneous layer:
                    # integral exp[-tau/mu0] exp[-tau/mu] d(tau)/mu.
                    attenuation_top = np.exp(-(tau_view_above + tau_sun_above))
                    coupling = mu0 / (mu + mu0)
                    layer_factor = 1.0 - np.exp(-dtau * (1.0 / mu + 1.0 / mu0))
                    specg += (
                        attenuation_top * coupling * layer_factor
                        * OMEGA[iwave, ig, j] * PHASE[iwave, j]
                        * SOLFLUX[iwave] / (4.0 * np.pi)
                    )

                tau_view_above += dtau / mu
                if sun_visible:
                    tau_sun_above += dtau / mu0

            trans_surface_view = np.exp(-tau_view_above)

            if TSURF <= 0.0:
                radground = planck(ISPACE, WAVE[iwave], TEMP[NLAYIN - 1])
            else:
                radground = planck(ISPACE, WAVE[iwave], TSURF) * EMISSIVITY[iwave]
            specg += trans_surface_view * radground

            # Direct sunlight reflected by the surface traverses the atmosphere
            # once downward and once upward.
            if sun_visible:
                trans_surface_solar = np.exp(-tau_sun_above)
                specg += (
                    trans_surface_view * trans_surface_solar
                    * SOLFLUX[iwave] * mu0 * BRDF[iwave]
                )

            SPECOUT[iwave, ig] = specg

    return SPECOUT







###############################################################################################
# Faster gas overlap (random overlap with resort-rebin), giving the same results as k_overlap
# and k_overlapg.
#
# When the running k-distribution x and the next gas's y are "separated" (x_i + y_last <= x_{i+1} + y_0
# for all i, both ascending), the NG*NG sums x_i + y_j are already in ascending order i*NG + j, so the
# sort in rank is known and the rebinning is a fixed linear map: out_k = sum_i x_i A_ik + sum_j y_j B_jk.
# The same holds with the roles of x and y exchanged. A and B are rank's own coefficients for that order.
# The gradients go through the same map, as in rankg. Merges that are not separated use rank/rankg as before.
###############################################################################################

@jit(nopython=True)
def _rank_coeffs(weight, del_g):
    """
    Coefficients C(NG,NLOOP) of rank(weight, cont, del_g) = C @ cont, for cont already in ascending order
    """
    ng = len(del_g)
    nloop = len(weight)
    g_ord = np.zeros(ng+1)
    g_ord[1:] = np.cumsum(del_g)
    g_ord[ng] = 1
    gdist = np.cumsum(weight)
    C = np.zeros((ng, nloop))
    ig = 0
    sum1 = 0.0
    for iloop in range(nloop):
        if ig >= ng:    #all the bins are complete
            break
        if gdist[iloop] < g_ord[ig+1] and ig < ng:
            C[ig, iloop] += weight[iloop]
            sum1 = sum1 + weight[iloop]
        else:
            frac = (g_ord[ig+1] - gdist[iloop-1])/(gdist[iloop] - gdist[iloop-1])
            C[ig, iloop] += frac*weight[iloop]
            sum1 = sum1 + frac*weight[iloop]
            C[ig, :] = C[ig, :]/sum1
            ig = ig + 1
            if ig < ng:
                sum1 = (1.0-frac)*weight[iloop]
                C[ig, iloop] = (1.0-frac)*weight[iloop]
    if ig == ng-1:
        C[ig, :] = C[ig, :]/sum1
    return C


_OVERLAP_MAPS = {}

def _overlap_maps(del_g):
    """
    A(NG,NG) and B(NG,NG) of the separated merges for the g-ordinate widths del_g (cached)
    """
    del_g = np.asarray(del_g)
    key = (str(del_g.dtype), tuple(del_g.tolist()))
    if key not in _OVERLAP_MAPS:
        ng = len(del_g)
        weight = np.zeros(ng*ng)
        for ig in range(ng):
            for jg in range(ng):
                weight[ig*ng+jg] = del_g[ig]*del_g[jg]
        C = _rank_coeffs(weight, del_g).reshape(ng, ng, ng)   #(k, i, j)
        _OVERLAP_MAPS[key] = (np.ascontiguousarray(C.sum(2).T), np.ascontiguousarray(C.sum(1).T))
    return _OVERLAP_MAPS[key]


@jit(nopython=True)
def _separation(x, y):
    """
    0 if the merge of x and y is not separated, 1 if the sums are in order i*NG+j, 2 if in order j*NG+i
    """
    ng = len(x)
    sep_i = True
    sep_j = True
    for i in range(ng-1):
        if x[i] > x[i+1] or y[i] > y[i+1]:
            return 0
        if x[i] + y[ng-1] > x[i+1] + y[0]:
            sep_i = False
        if y[i] + x[ng-1] > y[i+1] + x[0]:
            sep_j = False
    if sep_i:
        return 1
    if sep_j:
        return 2
    return 0


@jit(nopython=True)
def _merge_runs(x, y):
    """
    Order of the NG*NG sums x_i + y_j (index i*NG+j) when y is ascending: each i gives an ascending run,
    so the sort is a bottom-up merge of the runs (stable) instead of a general sort
    """
    ng = len(x)
    n = ng*ng
    va = np.empty(n)
    ia = np.empty(n, dtype=np.int64)
    for i in range(ng):
        for j in range(ng):
            va[i*ng+j] = x[i] + y[j]
            ia[i*ng+j] = i*ng+j
    vb = np.empty(n)
    ib = np.empty(n, dtype=np.int64)
    width = ng
    while width < n:
        for lo in range(0, n, 2*width):
            mid = min(lo+width, n)
            hi = min(lo+2*width, n)
            i, j, o = lo, mid, lo
            while i < mid and j < hi:
                if va[j] < va[i]:
                    vb[o] = va[j]; ib[o] = ia[j]; j += 1
                else:
                    vb[o] = va[i]; ib[o] = ia[i]; i += 1
                o += 1
            while i < mid:
                vb[o] = va[i]; ib[o] = ia[i]; i += 1; o += 1
            while j < hi:
                vb[o] = va[j]; ib[o] = ia[j]; j += 1; o += 1
        va, vb = vb, va
        ia, ib = ib, ia
        width *= 2
    return va, ia


@jit(nopython=True)
def _rank_sorted(cont, weight, del_g, grad, n):
    """
    The rebinning loop of rank/rankg for samples already sorted (cont ascending, with their weights and gradients)
    """
    ng = len(del_g)
    nloop = len(cont)
    g_ord = np.zeros(ng+1)
    g_ord[1:] = np.cumsum(del_g)
    g_ord[ng] = 1
    gdist = np.cumsum(weight)
    k_g = np.zeros(ng)
    dkdq = np.zeros((ng, grad.shape[1]))
    ig = 0
    sum1 = 0.0
    for iloop in range(nloop):
        if ig >= ng:    #all the bins are complete
            break
        cw = cont[iloop]*weight[iloop]
        if gdist[iloop] < g_ord[ig+1] and ig < ng:
            k_g[ig] = k_g[ig] + cw
            for p in range(n):
                dkdq[ig,p] += grad[iloop,p]*weight[iloop]
            sum1 = sum1 + weight[iloop]
        else:
            frac = (g_ord[ig+1] - gdist[iloop-1])/(gdist[iloop] - gdist[iloop-1])
            k_g[ig] = k_g[ig] + frac*cw
            for p in range(n):
                dkdq[ig,p] += frac*grad[iloop,p]*weight[iloop]
            sum1 = sum1 + frac*weight[iloop]
            k_g[ig] = k_g[ig]/sum1
            for p in range(n):
                dkdq[ig,p] = dkdq[ig,p]/sum1
            ig = ig + 1
            if ig < ng:
                sum1 = (1.0-frac)*weight[iloop]
                k_g[ig] = (1.0-frac)*cw
                for p in range(n):
                    dkdq[ig,p] = (1.0-frac)*grad[iloop,p]*weight[iloop]
    if ig == ng-1:
        k_g[ig] = k_g[ig]/sum1
        for p in range(n):
            dkdq[ig,p] = dkdq[ig,p]/sum1
    return k_g, dkdq


@jit(nopython=True)
def _is_ascending(y):
    for j in range(len(y)-1):
        if y[j] > y[j+1]:
            return False
    return True


@jit(nopython=True)
def _k_overlap_fast(del_g, k_w_g_l_gas, amount_layer, A, B):
    """
    As k_overlap
    """
    NWAVE, NG, NLAYER, NGAS = k_w_g_l_gas.shape
    tau_w_g_l = np.zeros((NWAVE, NG, NLAYER))
    if NGAS == 1:
        for iwave in range(NWAVE):
            for ig in range(NG):
                for ilayer in range(NLAYER):
                    tau_w_g_l[iwave,ig,ilayer] = k_w_g_l_gas[iwave,ig,ilayer,0]*amount_layer[0,ilayer]
        return tau_w_g_l
    random_weight = np.zeros(NG*NG)
    for ig in range(NG):
        for jg in range(NG):
            random_weight[ig*NG+jg] = del_g[ig]*del_g[jg]
    random_tau = np.zeros(NG*NG)
    y = np.zeros(NG)
    for iwave in range(NWAVE):
        for ilayer in range(NLAYER):
            tau_g = np.zeros(NG)
            for igas in range(NGAS-1):
                for g in range(NG):
                    y[g] = k_w_g_l_gas[iwave,g,ilayer,igas+1]*amount_layer[igas+1,ilayer]
                if igas == 0:
                    x = np.zeros(NG)
                    for g in range(NG):
                        x[g] = k_w_g_l_gas[iwave,g,ilayer,0]*amount_layer[0,ilayer]
                    if x[NG-1] <= 0:      #opacity due to first gas negligible
                        tau_g = y.copy()
                        continue
                    if y[NG-1] <= 0:      #opacity due to second gas negligible
                        tau_g = x
                        continue
                else:
                    if y[NG-1] <= 0:      #opacity due to next gas negligible
                        continue
                    if tau_g[NG-1] <= 0:  #opacity due to previous gases negligible
                        tau_g = y.copy()
                        continue
                    x = tau_g
                sep = _separation(x, y)
                if sep == 0 and _is_ascending(y):
                    cont, idx = _merge_runs(x, y)
                    tau_g, dummy = _rank_sorted(cont, random_weight[idx], del_g, np.zeros((NG*NG,1)), 0)
                elif sep == 0:
                    for ig in range(NG):
                        for jg in range(NG):
                            random_tau[ig*NG+jg] = x[ig] + y[jg]
                    tau_g = rank(random_weight.copy(), random_tau.copy(), del_g)
                else:
                    if sep == 2:
                        x, y = y.copy(), x.copy()
                    out = np.zeros(NG)
                    for k in range(NG):
                        s = 0.0
                        for i in range(NG):
                            s += x[i]*A[i,k] + y[i]*B[i,k]
                        out[k] = s
                    tau_g = out
            tau_w_g_l[iwave,:,ilayer] = tau_g
    return tau_w_g_l



@jit(nopython=True)
def _k_overlapg_fast(del_g, k_w_g_l_gas, dkdp_w_g_l_gas, amount_layer, A, B):
    """
    As k_overlapg (same bookkeeping of the gradients: columns 0..NGAS-1 with respect to the amount of each gas), for
    NPAR parameters of the k-coefficients at once (dkdp_w_g_l_gas(NWAVE,NG,NLAYER,NGAS,NPAR), e.g. temperature and
    ln(pressure)): the derivatives with respect to the parameters are in the NPAR columns after the last gas merged
    so far, and in columns NGAS..NGAS+NPAR-1 of the output. The merges and rankings are done once for all of them.
    """
    NWAVE, NG, NLAYER, NGAS = k_w_g_l_gas.shape
    NPAR = dkdp_w_g_l_gas.shape[4]
    NCOL = NGAS + NPAR
    tau_w_g_l = np.zeros((NWAVE, NG, NLAYER))
    dk_w_g_l_param = np.zeros((NWAVE, NG, NLAYER, NCOL))
    if NGAS == 1:
        for iwave in range(NWAVE):
            for ig in range(NG):
                for ilayer in range(NLAYER):
                    tau_w_g_l[iwave,ig,ilayer] = k_w_g_l_gas[iwave,ig,ilayer,0]*amount_layer[0,ilayer]
                    dk_w_g_l_param[iwave,ig,ilayer,0] = k_w_g_l_gas[iwave,ig,ilayer,0]
                    for ip in range(NPAR):
                        dk_w_g_l_param[iwave,ig,ilayer,1+ip] = dkdp_w_g_l_gas[iwave,ig,ilayer,0,ip]*amount_layer[0,ilayer]
        return tau_w_g_l, dk_w_g_l_param
    random_weight = np.zeros(NG*NG)
    for ig in range(NG):
        for jg in range(NG):
            random_weight[ig*NG+jg] = del_g[ig]*del_g[jg]
    random_tau = np.zeros(NG*NG)
    random_grad = np.zeros((NG*NG, NCOL))
    y = np.zeros(NG)
    for iwave in range(NWAVE):
        for ilayer in range(NLAYER):
            amount = amount_layer[:,ilayer]
            tau_g = np.zeros(NG)
            dk_g_param = np.zeros((NG, NCOL))
            for igas in range(NGAS-1):
                for g in range(NG):
                    y[g] = k_w_g_l_gas[iwave,g,ilayer,igas+1]*amount[igas+1]
                #Gradients of the two k-distributions being merged (the sum of a pair has gradient gx_i + gy_j)
                gx = np.zeros((NG, NCOL))
                gy = np.zeros((NG, NCOL))
                if igas == 0:
                    x = np.zeros(NG)
                    for g in range(NG):
                        x[g] = k_w_g_l_gas[iwave,g,ilayer,0]*amount[0]
                    if x[NG-1] <= 0:      #opacity due to first gas negligible
                        tau_g = y.copy()
                        for g in range(NG):
                            dk_g_param[g,1] = k_w_g_l_gas[iwave,g,ilayer,1]
                            for ip in range(NPAR):
                                dk_g_param[g,2+ip] = dkdp_w_g_l_gas[iwave,g,ilayer,1,ip]*amount[1]
                        continue
                    if y[NG-1] <= 0:      #opacity due to second gas negligible
                        tau_g = x
                        for g in range(NG):
                            dk_g_param[g,0] = k_w_g_l_gas[iwave,g,ilayer,0]
                            for ip in range(NPAR):
                                dk_g_param[g,2+ip] = dkdp_w_g_l_gas[iwave,g,ilayer,0,ip]*amount[0]
                        continue
                    for g in range(NG):
                        gx[g,0] = k_w_g_l_gas[iwave,g,ilayer,0]
                        gy[g,1] = k_w_g_l_gas[iwave,g,ilayer,1]
                        for ip in range(NPAR):
                            gx[g,2+ip] = dkdp_w_g_l_gas[iwave,g,ilayer,0,ip]*amount[0]
                            gy[g,2+ip] = dkdp_w_g_l_gas[iwave,g,ilayer,1,ip]*amount[1]
                else:
                    if y[NG-1] <= 0:      #opacity due to next gas negligible: parameter columns move one along
                        for g in range(NG):
                            for ip in range(NPAR-1, -1, -1):
                                dk_g_param[g,igas+2+ip] = dk_g_param[g,igas+1+ip]
                            dk_g_param[g,igas+1] = 0.0
                        continue
                    if tau_g[NG-1] <= 0:  #opacity due to previous gases negligible
                        tau_g = y.copy()
                        for g in range(NG):
                            dk_g_param[g,igas+1] = k_w_g_l_gas[iwave,g,ilayer,igas+1]
                            for ip in range(NPAR):
                                dk_g_param[g,igas+2+ip] = dkdp_w_g_l_gas[iwave,g,ilayer,igas+1,ip]*amount[igas+1]
                        continue
                    x = tau_g
                    for g in range(NG):
                        for p in range(igas+1):
                            gx[g,p] = dk_g_param[g,p]
                        gy[g,igas+1] = k_w_g_l_gas[iwave,g,ilayer,igas+1]
                        for ip in range(NPAR):
                            gx[g,igas+2+ip] = dk_g_param[g,igas+1+ip]
                            gy[g,igas+2+ip] = dkdp_w_g_l_gas[iwave,g,ilayer,igas+1,ip]*amount[igas+1]
                n = igas + 2 + NPAR
                sep = _separation(x, y)
                if sep == 0 and _is_ascending(y):
                    cont, idx = _merge_runs(x, y)
                    gsorted = np.zeros((NG*NG, NCOL))
                    for s_ in range(NG*NG):
                        ii = idx[s_] // NG
                        jj = idx[s_] - ii*NG
                        for p in range(n):
                            gsorted[s_,p] = gx[ii,p] + gy[jj,p]
                    tau_g, dk_g_param = _rank_sorted(cont, random_weight[idx], del_g, gsorted, n)
                elif sep == 0:
                    for ig in range(NG):
                        for jg in range(NG):
                            random_tau[ig*NG+jg] = x[ig] + y[jg]
                            for p in range(NCOL):
                                random_grad[ig*NG+jg,p] = gx[ig,p] + gy[jg,p]
                    tau_g, dk_new = rankg(random_weight.copy(), random_tau.copy(), del_g, random_grad.copy(), n)
                    dk_g_param = dk_new
                else:
                    if sep == 2:
                        x, y = y.copy(), x.copy()
                        gx, gy = gy, gx
                    out = np.zeros(NG)
                    dout = np.zeros((NG, NCOL))
                    for k in range(NG):
                        s = 0.0
                        for i in range(NG):
                            s += x[i]*A[i,k] + y[i]*B[i,k]
                            for p in range(n):
                                dout[k,p] += gx[i,p]*A[i,k] + gy[i,p]*B[i,k]
                        out[k] = s
                    tau_g = out
                    dk_g_param = dout
            tau_w_g_l[iwave,:,ilayer] = tau_g
            dk_w_g_l_param[iwave,:,ilayer,:] = dk_g_param
    return tau_w_g_l, dk_w_g_l_param

def k_overlap_fast(del_g, k_w_g_l_gas, amount_layer):
    """
    Same as k_overlap (random overlap of the k-distributions of several gases), faster
    """
    A, B = _overlap_maps(del_g)
    return _k_overlap_fast(np.asarray(del_g), np.ascontiguousarray(k_w_g_l_gas), np.ascontiguousarray(amount_layer), A, B)


def k_overlapg_fast(del_g, k_w_g_l_gas, dkdT_w_g_l_gas, amount_layer):
    """
    Same as k_overlapg (random overlap of the k-distributions of several gases, with gradients), faster.

    dkdT_w_g_l_gas can be (NWAVE,NG,NLAYER,NGAS), as in k_overlapg (output (NWAVE,NG,NLAYER,NGAS+1)), or
    (NWAVE,NG,NLAYER,NGAS,NPAR) with the derivatives with respect to NPAR parameters of the k-coefficients (e.g.
    temperature and ln(pressure); output (NWAVE,NG,NLAYER,NGAS+NPAR)), calculated with a single overlap
    """
    A, B = _overlap_maps(del_g)
    dkdp = np.asarray(dkdT_w_g_l_gas)
    if dkdp.ndim == 4:
        dkdp = dkdp[..., None]
    return _k_overlapg_fast(np.asarray(del_g), np.ascontiguousarray(k_w_g_l_gas), np.ascontiguousarray(dkdp),
                            np.ascontiguousarray(amount_layer), A, B)
