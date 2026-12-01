#!/usr/local/bin/python3
# -*- coding: utf-8 -*-
#
# archNEMESIS - Python implementation of the NEMESIS radiative transfer and retrieval code
# Spectroscopy_0.py - Subroutines to store the absorption cross sections.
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


import os
import os.path
import hashlib
from typing import NamedTuple

import numpy as np
import scipy
from numba import jit, njit


import archnemesis as ans
from archnemesis.enum import (
    WaveUnitEnum,
    #SpectraUnitEnum,
    SpectralCalculationModeEnum,
    SpectroscopicLineProfileEnum,
    #GasEnum
)
from archnemesis.enum.map import SpectroscopicLineProfileEnum_to_lineshape_fn

from archnemesis.helpers import h5py_helper, path_redirect
from archnemesis.Data.path_data import (
    archnemesis_path,
    archnemesis_resolve_path,
)


import copy

import archnemesis.cfg.logs as logging
#from tests.files.Mars_solar_occultation.create_spectroscopy_runtime import Spectroscopy
_lgr = logging.getLogger(__name__)
_lgr.setLevel(logging.INFO)

###############################################################################################

"""
Created on Tue Jul 22 17:27:12 2021

@author: juanalday

State Vector Class.
"""

BINARY_K_ABS_PACK_INTO_FLOAT_FACTOR : float = 1.0E20

#Setting a default path for the partition function database (TIPS2025)
default_pf_base = archnemesis_path()+'/archnemesis/Data/partition_functions/tips2025.h5'

class MolDatabaseSpecification(NamedTuple):
    mol_id : int
    iso_id : int
    pf_dbase : str
    line_data_dbase : str
    continuum_dbase : str

class MolLineDataParams(NamedTuple):
    lineshape : SpectroscopicLineProfileEnum = SpectroscopicLineProfileEnum.VOIGT
    wn_calc_window : float = 25.0
    wn_approx_window : float = 75.0
    amb_gas : tuple[ans.enum.AmbientGasEnum,...] = (ans.enum.AmbientGasEnum.AIR,),
    s_min : float = -1.0,
    s_floor : float = 0.0,
    isotopic_abundance : None | float | np.ndarray = None
    include_pressure_shift : bool = True
    include_continuum : bool = True
    include_lines : bool = True
    use_cache : bool = True


# Cache of the look-up tables read by Spectroscopy_0.read_tables(), shared by all the Spectroscopy objects of
# this process. Forward models work on deep copies of the reference Spectroscopy class and read the tables on
# every call, so without the cache the same tables are read again for every forward model.
# Key: table type, each table's path, modification time and size, and the wavelengths read. The arrays are made
# read-only, so that nothing can modify the shared copy (Spectroscopy.K must be replaced with edit_K, not modified in
# place). Set TABLE_CACHE_ENABLED = False to read the tables every time (e.g. to save memory).
TABLE_CACHE_ENABLED = True
_TABLE_CACHE = {}
_TABLE_CACHE_MAXSIZE = 8


def _table_cache_key(ilbl, locations, wave):
    files = []
    for loc in locations:
        st = os.stat(archnemesis_resolve_path(loc))
        files.append((str(loc), st.st_mtime_ns, st.st_size))
    return (int(ilbl), tuple(files), hashlib.sha1(np.ascontiguousarray(wave, dtype=float).tobytes()).hexdigest())


def clear_table_cache():
    """
    Empty the cache of look-up tables used by Spectroscopy_0.read_tables()
    """
    _TABLE_CACHE.clear()


class Spectroscopy_0:

    def __init__(
            self, 
            RUNNAME: str = '', 
            ILBL: SpectralCalculationModeEnum = SpectralCalculationModeEnum.LINE_BY_LINE_TABLES, 
            #NGAS: int = 0, 
            ONLINE: bool = False,
        ):

        """
        Inputs
        ------
        @param ISPACE: int,
            Flag indicating the units of the spectral coordinate:
            (0) Wavenumber (cm-1) 
            (1) Wavelength (um)
        @param ILBL: SpectralCalculationMode enum,
            Flag indicating if the calculations are performed using:
            - K_TABLES (0) - Pre-tabulated correlated-k tables
            - LINE_BY_LINE_RUNTIME (1) - Calculate line-by-line during runtime  
            - LINE_BY_LINE_TABLES (2) - Pre-tabulated line-by-line tables
        @param ONLINE: bool,
            Flag indicating whether the look-up tables must be read and stored on memory (False), 
            or they are read online when calling calc_klbl or calc_k (True)
        @param NGAS: int,
            Number of active gases to include in the atmosphere
        @param ID: 1D array,
            Gas ID for each active gas (using Gas enum)
        @param ISO: 1D array,
            Isotope ID for each gas, default 0 for all isotopes in terrestrial relative abundance
        @param LOCATION: 1D array,
            List of strings indicating where the .lta or .kta tables are stored for each of the gases
        @param NWAVE: int,
            Number of wavelengths included in the K-tables or LBL-tables
        @param WAVE: 1D array,
            Wavelengths at which the K-tables or LBL-tables are defined
        @param NP: int,
            Number of pressure levels at which the K-tables or LBL-tables were computed
        @param NT: int,
            Number of temperature levels at which the K-tables or LBL-tables were computed
        @param PRESS: 1D array
            Pressure levels at which the K-tables or LBL-tables were computed (Pa)
        @param TEMP: 1D array
            Temperature levels at which the K-tables or LBL-tables were computed (K)
        @param NG: int,
            Number of g-ordinates included in the k-tables (NG=1 for line-by-line)
        @param G_ORD: 1D array,
            G-ordinates
        @param DELG: 1D array,
            Intervals of g-ordinates
        @param FWHM: real,
            Full-width at half maximum (only in case of K-tables)


        @param LOCATION_LD: 1D array,
            If ILBL = 1, List of strings indicating the paths to the line databases to use
        @param LOCATION_PF: 1D array,
            If ILBL = 1, List of strings indicating the paths to the partition function database to use
        @param LOCATION_CD: 1D array,
            If ILBL = 1, List of strings indicating the paths to the continuum database to use
        @param LINE_DATA_PARAMS: 1D array of tuples
            IF ILBL = 1, Dictionary including the information required to calculate the absorption cross sections for each gas. The information to include is:
                - lineshape : Integer indicating the lineshape to use (enum is SpectroscopicLineProfileEnum) (default is VOIGT lineshape).
                - wn_calc_window : Wavenumber region around a line where the line calculations are performed (default = 25 cm-1).
                - wn_approx_window : Wavenumber region around a line up to which an approximation for the wings are included (default = 75 cm-1).
                - amb_gas : List of ambient gases (default = [ans.enum.AmbientGasEnum.AIR]),
                - s_min : float = -1.0,
                - s_floor : float = 0.0,
                - isotopic_abundance : If not None, abundance of each isotope to calculate the overall absorption by the gas (default = None, which uses standard isotopic abundances in the RADTRAN dictionary)
                - include_pressure_shift : If True, it applies the pressure-induced shift in the position of the lines (default = True)
                - include_continuum : If True, it applies a pseudo-continuum from weak lines (default = True)
                - include_lines : If True, it adds the absorption from the lines (default = True)
                - use_cache : If True, the calculations are optimised using a cache (default = True)

        
        Methods
        -------
        Spectroscopy_0.edit_WAVE()
        Spectroscopy_0.edit_K()
        Spectroscopy_0.write_hdf5()
        Spectroscopy_0.read_hdf5()
        Spectroscopy_0.read_lls()
        Spectroscopy_0.read_kls()
        Spectroscopy_0.read_header()
        Spectroscopy_0.read_tables()
        Spectroscopy_0.write_table_hdf5()
        Spectroscopy_0.calc_klbl()
        Spectroscopy_0.calc_k()
        Spectroscopy_0.calc_klblg()
        Spectroscopy_0.calc_kg()
        """


        # Input parameters with validation
        self.runname = RUNNAME
        #self.ILBL = SpectralCalculationModeEnum(ILBL) if not isinstance(ILBL, SpectralCalculationMode) else ILBL
        #self.NGAS = NGAS
        self.NGAS = 0
        self.ONLINE = ONLINE

        # Attributes with proper typing
        #self.ISPACE: Optional[WaveUnitEnum] = None
        self.ID: None | np.ndarray = None  # Array of Gas enum values (NGAS)
        self.ISO = None       #(NGAS)
        self._locations = path_redirect.PathRedirectList() #(NGAS)
        self._locations_ld = path_redirect.PathRedirectList() #(NGAS)
        self._locations_pf = path_redirect.PathRedirectList() #(NGAS)
        self._locations_cd = path_redirect.PathRedirectList() #(NGAS)
        self.NWAVE = None     
        self.WAVE = None      #(NWAVE)
        self.NP = None
        self.NT = None
        self.PRESS = None     #(NP)
        self.TEMP = None      #(NT)
        self.NG = None
        self.G_ORD = None     #(NG)
        self.DELG = None      #(NG)
        self.FWHM = None
        
        self.K = None #(NWAVE,NG,NP,NT,NGAS)
        
        # private attributes
        self._ilbl = None
        self._ispace = None
        self._iproc = None
        self._locations_initialised = False
        self._locations_ld_initialised = False
        self._locations_pf_initialised = False
        self._locations_cd_initialised = False
        
        # set property values
        self.ILBL = ILBL
        self.ISPACE = WaveUnitEnum.Wavenumber_cm  # Default value

    @property
    def LOCATION(self) -> list[str]:
        # NOTE: paths are stored as strings so we should be able to use `str.startswith(...)` to match them up.
        if not self._locations_initialised:
            return None
        return self._locations

    @LOCATION.setter
    def LOCATION(self, value) -> None:
        if value is None:
            self._locations_initialised = False
        else:
            self._locations._raw_paths = [x for x in value]
            self._locations_initialised = True

    @property
    def LOCATION_LD(self) -> list[str]:
        # NOTE: paths are stored as strings so we should be able to use `str.startswith(...)` to match them up.
        if not self._locations_ld_initialised:
            return None
        return self._locations_ld
    
    @LOCATION_LD.setter
    def LOCATION_LD(self, value) -> None:
        if value is None:
            self._locations_ld_initialised = False
        else:
            self._locations_ld._raw_paths = [x for x in value]
            self._locations_ld_initialised = True

    @property
    def LOCATION_PF(self) -> list[str]:
        # NOTE: paths are stored as strings so we should be able to use `str.startswith(...)` to match them up.
        if not self._locations_pf_initialised:
            return None
        return self._locations_pf
    
    @LOCATION_PF.setter
    def LOCATION_PF(self, value) -> None:
        if value is None:
            self._locations_pf_initialised = False
        else:
            self._locations_pf._raw_paths = [x for x in value]
            self._locations_pf_initialised = True

    @property
    def LOCATION_CD(self) -> list[str]:
        # NOTE: paths are stored as strings so we should be able to use `str.startswith(...)` to match them up.
        if not self._locations_cd_initialised:
            return None
        return self._locations_cd
    
    @LOCATION_CD.setter
    def LOCATION_CD(self, value) -> None:
        if value is None:
            self._locations_cd_initialised = False
        else:
            self._locations_cd._raw_paths = [x for x in value]
            self._locations_cd_initialised = True

    @property
    def RUNNAME(self):
        return self.runname
    
    @property
    def ILBL(self) -> SpectralCalculationModeEnum:
        return self._ilbl
    
    @ILBL.setter
    def ILBL(self, value):
        self._ilbl = SpectralCalculationModeEnum(value)
    
    @property
    def IPROC(self) -> list[SpectroscopicLineProfileEnum]:
        return self._iproc

    @IPROC.setter
    def IPROC(self, value):
        if value is None:
            self._iproc = None
        else:
            self._iproc = [SpectroscopicLineProfileEnum(v) for v in value]

    @property
    def ISPACE(self) -> WaveUnitEnum:
        return self._ispace
    
    @ISPACE.setter
    def ISPACE(self, value):
        self._ispace = WaveUnitEnum(value)
    
    
    

    ######################################################################################################

    def assess(self):
        """
        Subroutine to assess whether the variables of the Spectroscopy class are correct
        """   
        # Checking common parameters
        assert isinstance(self.ILBL, SpectralCalculationModeEnum), \
            'ILBL must be SpectralCalculationMode enum'

        if self.ISPACE is not None:
            assert isinstance(self.ISPACE, WaveUnitEnum), \
                'ISPACE must be WaveUnitEnum enum'
            assert self.ISPACE in (WaveUnitEnum.Wavenumber_cm, WaveUnitEnum.Wavelength_um), \
                'ISPACE must be Wavenumber_cm or Wavelength_um'

        assert np.issubdtype(type(self.NGAS), np.integer) == True , \
            'NGAS must be int'
        assert self.NGAS >= 0 , \
            'NGAS must be >=0'

        #Checking that LOCATION exists if we use k-tables or lbl-tables
        if self.ILBL != 1:
            if self.NGAS>0:
                assert len(self.LOCATION) == self.NGAS , \
                    'LOCATION must have size (NGAS)'
        #If ILBL = 1, then we need to defined LOCATION_LD, LOCATION_PF, LOCATION_CD
        else:
            if self.NGAS>0:
                assert len(self.LOCATION_LD) == self.NGAS , \
                    'LOCATION_LD must have size (NGAS)'
                assert len(self.LOCATION_PF) == self.NGAS , \
                    'LOCATION_PF must have size (NGAS)'
                assert len(self.LOCATION_CD) == self.NGAS , \
                    'LOCATION_CD must have size (NGAS)'

        if self.ILBL == 1:

            assert self.ID is not None , \
                'ID must be defined when ILBL=1'
            assert len(self.ID) == self.NGAS , \
                'ID must have size (NGAS)'

            assert self.ISO is not None , \
                'ISO must be defined when ILBL=1'
            assert len(self.ISO) == self.NGAS , \
                'ISO must have size (NGAS)'

            assert self.WAVE is not None, \
                'WAVE must be defined when ILBL=1'
            
            assert self.ISPACE is not None, \
                'ISPACE must be defined when ILBL=1'
            
            #x = getattr(self, 'LINE_DATA', None)
            #assert x is not None, \
            #    "LINE_DATA must be defined when ILBL=1"
            #assert len(x) == self.NGAS, \
            #    "LINE_DATA must have size (NGAS)"

            x = getattr(self, 'LINE_DATA_PARAMS', None)
            assert x is not None, \
                "LINE_DATA_PARAMS must be defined when ILBL=1"
            assert len(x) == self.NGAS, \
                "LINE_DATA_PARAMS must have size (NGAS)"

    ######################################################################################################
    def summary_info(self):
        """
        Subroutine to print summary of information about the class
        """    

        from archnemesis.Data import gas_info

        msg = f'\n#===== SUMMARY =====#\n\tSpectroscopy_0 instance at memory location {id(self)}'
        if self.ILBL==SpectralCalculationModeEnum.K_TABLES:
            msg += f'\n\tCalculation type ILBL ::  {(self.ILBL," (k-distribution)")}'
            msg += f'\n\tNumber of radiatively-active gaseous species ::  {(self.NGAS)}'
            gasname = ['']*self.NGAS
            for i in range(self.NGAS):
                gasname1 = gas_info[str(self.ID[i])]['name']
                if self.ISO[i]!=0:
                    gasname1 = gasname1+' ('+str(self.ISO[i])+')'
                gasname[i] = gasname1
            msg += f'\n\tGaseous species ::  {(gasname)}'

            msg += f'\n\tNumber of g-ordinates ::  {(self.NG)}'

            msg += f'\n\tNumber of spectral points ::  {(self.NWAVE)}'
            msg += f"\n\tWavelength range ::  {(self.WAVE.min(),'-',self.WAVE.max())}"
            msg += f'\n\tStep size ::  {(self.WAVE[1]-self.WAVE[0])}'

            msg += f'\n\tSpectral resolution of the k-tables (FWHM) ::  {(self.FWHM)}'

            msg += f'\n\tNumber of temperature levels ::  {(self.NT)}'
            msg += f"\n\tTemperature range ::  {(self.TEMP.min(),'-',self.TEMP.max())}"

            msg += f'\n\tNumber of pressure levels ::  {(self.NP)}'
            msg += f"\n\tPressure range ::  {(self.PRESS.min(),'-',self.PRESS.max())}"

        elif self.ILBL==SpectralCalculationModeEnum.LINE_BY_LINE_TABLES:
            msg += f'\n\tCalculation type ILBL ::  {(self.ILBL," (line-by-line)")}'
            msg += f'\n\tNumber of radiatively-active gaseous species ::  {(self.NGAS)}'
            gasname = ['']*self.NGAS
            for i in range(self.NGAS):
                gasname1 = gas_info[str(self.ID[i])]['name']
                if self.ISO[i]!=0:
                    gasname1 = gasname1+' ('+str(self.ISO[i])+')'
                gasname[i] = gasname1
            msg += f'\n\tGaseous species ::  {(gasname)}'

            msg += f'\n\tNumber of spectral points ::  {(self.NWAVE)}'
            msg += f"\n\tWavelength range ::  {(self.WAVE.min(),'-',self.WAVE.max())}"
            msg += f'\n\tStep size ::  {(self.WAVE[1]-self.WAVE[0])}'

            msg += f'\n\tNumber of temperature levels ::  {(self.NT)}'
            msg += f"\n\tTemperature range ::  {(self.TEMP.min(),'-',self.TEMP.max())}"

            msg += f'\n\tNumber of pressure levels ::  {(self.NP)}'
            msg += f"\n\tPressure range ::  {(self.PRESS.min(),'-',self.PRESS.max())}"

        elif self.ILBL==SpectralCalculationModeEnum.LINE_BY_LINE_RUNTIME:
            msg += f'\n\tCalculation type ILBL ::  {(self.ILBL," (line-by-line runtime)")}'
            msg += f'\n\tNumber of radiatively-active gaseous species ::  {(self.NGAS)}'
            gasname = ['']*self.NGAS
            for i in range(self.NGAS):
                gasname1 = gas_info[str(self.ID[i])]['name']
                if self.ISO[i]!=0:
                    gasname1 = gasname1+' ('+str(self.ISO[i])+')'
                gasname[i] = gasname1
            msg += f'\n\tGaseous species ::  {(gasname)}'

            msg += f'\n\tNumber of spectral points ::  {(self.NWAVE)}'
            msg += f"\n\tWavelength range ::  {(self.WAVE.min(),'-',self.WAVE.max())}"
            msg += f'\n\tStep size ::  {(self.WAVE[1]-self.WAVE[0])}'
        
        msg += '\n#===================#'
        _lgr.info(msg)


    ######################################################################################################
    def edit_WAVE(self, array):
        """
        Edit the wavenumbers (ISPACE=0) or wavelengths (ISPACE=1)
        @param array: 1D array (NWAVE)
        """
        WAVE_array = np.array(array)

        assert len(WAVE_array) == self.NWAVE,'WAVE should be (NWAVE)'

        self.WAVE = WAVE_array

    ######################################################################################################
    def edit_K(self, K_array):
        """
        Edit the k-coefficients (ILBL=0) or absorption cross sections (ILBL=2)
        @param K_array: 5D array (NWAVE,NG,NP,NT,NGAS) or 4D array (NWAVE,NP,NT,NGAS)
            K-coefficients or absorption cross sections
        """
        if not (isinstance(K_array, np.ndarray) and not K_array.flags.writeable):
            K_array = np.array(K_array)   #the cached (read-only) tables are used without copying them

        if self.ILBL==SpectralCalculationModeEnum.K_TABLES: #K-tables
            assert K_array.shape == (self.NWAVE, self.NG, self.NP, self.NT, self.NGAS),\
                'K should be (NWAVE,NG,NP,NT,NGAS) if ILBL=0 (K-tables)'
        elif self.ILBL==SpectralCalculationModeEnum.LINE_BY_LINE_TABLES: #LBL-tables
            assert K_array.shape == (self.NWAVE, self.NP, abs(self.NT), self.NGAS),\
                'K should be (NWAVE,NP,NT,NGAS) if ILBL=2 (LBL-tables)'
        else:
            raise ValueError('ILBL needs to be either 0 (K-tables) or 2 (LBL-tables)')

        self.K = K_array


    ######################################################################################################
    def set_table_location_redirects(self, redirects: tuple[tuple[str,str],...]):
        """
        Adds a group of redirects that means we can look in a different place for a file instead of
        having to copy files into different places.
        """
        for old_path, new_path in redirects:
            self._locations._path_redirects[old_path] = new_path
        
        return self

    def _set_once(self, attr : str, value):
        x = getattr(self, attr)
        if x is None:
            setattr(self, attr, value)
        elif isinstance(x, np.ndarray):
            if np.any(x != value):
                raise ValueError(f'Spectroscopy_0 instance cannot set attrbute `{attr}` to a different value than what it was initially set to. Initial value: {x}, new value: {value}')
        elif (x != value):
            raise ValueError(f'Spectroscopy_0 instance cannot set attrbute `{attr}` to a different value than what it was initially set to. Initial value: {x}, new value: {value}')

    def _append_to(self, attr : str, value, dtype):
        x = getattr(self, attr)
        if x is None:
            setattr(self, attr, np.array([value], dtype=dtype))
        else:
            setattr(self, attr, np.append(x, [value]))

    def add_line_by_line_table(self, fpath : str) -> None:
        if self.ILBL != SpectralCalculationModeEnum.LINE_BY_LINE_TABLES:
            raise AttributeError(f"To add line-by-line table information, `Spectroscopy_0` instance must have ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_TABLES. However, {self.ILBL=}")
    
        nwave,vmin,delv,npress,ntemp,gasID,isoID,presslevels,templevels = read_ltahead(fpath)
        
        if self.LOCATION is None:
            self.LOCATION = []
        self.LOCATION.append(fpath)

        self.ID = np.array([gasID],dtype=int) if self.ID is None else np.append(self.ID, [gasID])
        self.ISO = np.array([isoID],dtype=int) if self.ISO is None else np.append(self.ISO, [isoID])
        
        self._set_once('NWAVE', nwave)
        self._set_once('NP', npress)
        self._set_once('NT', ntemp)
        
        #assert np.all(self.NWAVE == self.NWAVE[0]), 'error :: Number of wavenumbers in all .lta files must be the same'
        #assert np.all(self.NP == self.NP[0]), 'error :: Number of pressure levels in all .lta files must be the same'
        #assert np.all(self.NT == self.NT[0]), 'error :: Number of temperature levels in all .lta files must be the same'
        
        self._set_once('NG', 1)
        self._set_once('G_ORD', np.array([0.0]))
        self._set_once('DELG', np.array([1.0]))
        self._set_once('PRESS', presslevels)
        self._set_once('TEMP', templevels)
        
        vmax = vmin + delv * (nwave-1)
        wavelta = np.linspace(vmin,vmax,nwave)
        self._set_once('WAVE', wavelta)
        
        self.NGAS += 1
    
    def add_k_table(self, fpath : str) -> None:
        if self.ILBL != SpectralCalculationModeEnum.K_TABLES:
            raise AttributeError(f"To add k-table information, `Spectroscopy_0` instance must have ILBL == SpectralCalculationModeEnum.K_TABLES. However, {self.ILBL=}")
    
        nwave,wavekta,fwhmk,npress,ntemp,ng,gasID,isoID,g_ord,del_g,presslevels,templevels = read_ktahead(fpath)
        
        if self.LOCATION is None:
            self.LOCATION = []
        self.LOCATION.append(fpath)

        self.ID = np.array([gasID],dtype=int) if self.ID is None else np.append(self.ID, [gasID])
        self.ISO = np.array([isoID],dtype=int) if self.ISO is None else np.append(self.ISO, [isoID])
        
        self._set_once('NWAVE', nwave)
        self._set_once('NP', npress)
        self._set_once('NT', ntemp)
        
        #assert np.all(self.NWAVE == self.NWAVE[0]), 'error :: Number of wavenumbers in all .lta files must be the same'
        #assert np.all(self.NP == self.NP[0]), 'error :: Number of pressure levels in all .lta files must be the same'
        #assert np.all(self.NT == self.NT[0]), 'error :: Number of temperature levels in all .lta files must be the same'
        
        self._set_once('NG', ng)
        self._set_once('G_ORD', g_ord)
        self._set_once('DELG', del_g)
        self._set_once('FWHM', fwhmk)
        self._set_once('PRESS', presslevels)
        self._set_once('TEMP', templevels)
        self._set_once('WAVE', wavekta)
        
        self.NGAS += 1
    
    def add_line_by_line_runtime(
            self, 
            mol_id : int,
            iso_id : int,
            waves : np.ndarray,
            fpath_ld : str, 
            fpath_pf : str | str = default_pf_base,
            fpath_pc : str | None = None,
            wave_unit : ans.enum.WaveUnitEnum = ans.enum.WaveUnitEnum.Wavenumber_cm,
            mol_line_data_params : MolLineDataParams = MolLineDataParams(),
    ) -> None:
        if self.ILBL != SpectralCalculationModeEnum.LINE_BY_LINE_RUNTIME:
            raise AttributeError(f"To add line-by-line runtime information, `Spectroscopy_0` instance must have ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_RUNTIME. However, {self.ILBL=}")
    
        self.ID = np.array([mol_id],dtype=int) if self.ID is None else np.append(self.ID, [mol_id])
        self.ISO = np.array([iso_id],dtype=int) if self.ISO is None else np.append(self.ISO, [iso_id])
        
        assert np.issubdtype(self.ID.dtype, np.int64), f"Spectroscopy_0.ID attribute must be an array of 64 bit intergers, but has {self.ID.dtype=}"
        assert np.issubdtype(self.ISO.dtype, np.int64), f"Spectroscopy_0.ISO attribute must be an array of 64 bit intergers, but has {self.ISO.dtype=}"
        
        self._set_once('NWAVE', waves.size)
        self._set_once('WAVE', waves)
        self._set_once('ISPACE', wave_unit)
        
        self.NG = None
        self.G_ORD = None
        self.DELG = None
        
        #Path to the LINE DATABASE
        if self.LOCATION_LD is None:
            self.LOCATION_LD = []
        self.LOCATION_LD.append(fpath_ld)

        #Path to the PARTITION FUNCTION DATABASE
        if self.LOCATION_PF is None:
            self.LOCATION_PF = []
        self.LOCATION_PF.append(fpath_pf)

        #Path to the PSEUDO-CONTINUUM DATABASE
        if self.LOCATION_CD is None:
            self.LOCATION_CD = []
        if fpath_pc is None:
            self.LOCATION_CD.append(fpath_ld)
        else:
            self.LOCATION_CD.append(fpath_pc)

        if getattr(self, 'LINE_DATA_PARAMS', None) is None:
            self.LINE_DATA_PARAMS = []
        
        self.LINE_DATA_PARAMS.append(
            mol_line_data_params
        )
        
        assert all(len(self.LINE_DATA_PARAMS[0].amb_gas) == len(x.amb_gas) for x in self.LINE_DATA_PARAMS), "For .lls RUNTIME format. All LINE_DATA instances must have the same number of ambient gasses"
        self.N_AMB_GASSES = len(self.LINE_DATA_PARAMS[0].amb_gas)
        
        if getattr(self, 'LINE_DATA', None) is None:
            self.LINE_DATA = []
        
        self.LINE_DATA.append(
            ans.LineData_0(
                mol_id, #ID of the gas
                int(iso_id), #Isotope ID of the gas
                ambient_gasses = mol_line_data_params.amb_gas,
                LINE_DATABASE=fpath_ld,
                CONTINUUM_DATABASE=fpath_pc,
                PARTITION_FUNCTION_DATABASE=fpath_pf,
                #cache=None,
            )
        )
        
        self.LINE_DATA[-1].fetch_partition_fn() # May as well do this now
        
        self.NGAS += 1
    
    def write_hdf5(self, runname, inside_telluric=False):
        """
        Write the information about the k-tables or lbl-tables into the HDF5 file

        @param runname: str
            Name of the Nemesis run
        """

        import h5py

        #Assessing that everything is correct
        self.assess()

        with h5py.File(runname+'.h5','a') as f:
            if inside_telluric is False:
                #Checking if Spectroscopy already exists
                if ('/Spectroscopy' in f)==True:
                    del f['Spectroscopy']   #Deleting the Spectroscopy information that was previously written in the file

                grp = f.create_group("Spectroscopy")
            else:
                #The Spectroscopy class must be inserted inside the Telluric class
                if ('/Telluric/Spectroscopy' in f)==True:
                    del f['Telluric/Spectroscopy']   #Deleting the Spectroscopy information that was previously written in the file

                grp = f.create_group("Telluric/Spectroscopy")

            #Writing the main dimensions
            dset = h5py_helper.store_data(grp, 'NGAS', self.NGAS)
            dset.attrs['title'] = "Number of radiatively active gases in atmosphere"

            dset = h5py_helper.store_data(grp, 'ILBL', int(self.ILBL))
            dset.attrs['title'] = "Spectroscopy calculation type"
            if self.ILBL==SpectralCalculationModeEnum.K_TABLES:
                dset.attrs['type'] = 'Correlated-k pre-tabulated look-up tables'
            elif self.ILBL==SpectralCalculationModeEnum.LINE_BY_LINE_TABLES:
                dset.attrs['type'] = 'Line-by-line pre-tabulated look-up tables'
            elif self.ILBL==SpectralCalculationModeEnum.LINE_BY_LINE_RUNTIME:
                dset.attrs['type'] = 'Line-by-line calculation during runtime'
            else:
                raise ValueError('error :: ILBL must be 0 or 2')

            if self.NGAS>0:

                if((self.ILBL==SpectralCalculationModeEnum.K_TABLES) or (self.ILBL==SpectralCalculationModeEnum.LINE_BY_LINE_TABLES)):
                    dt = h5py.special_dtype(vlen=str)
                    dset = h5py_helper.store_data(grp, 'LOCATION', self._locations._raw_paths,dtype=dt) # do not save the redirected paths.
                    dset.attrs['title'] = "Location of the pre-tabulated tables"

                if self.ILBL==SpectralCalculationModeEnum.LINE_BY_LINE_RUNTIME:

                    dset = h5py_helper.store_data(grp, 'ID', self.ID)
                    dset.attrs['title'] = "ID of the gaseous species"

                    dset = h5py_helper.store_data(grp, 'ISO', self.ISO)
                    dset.attrs['title'] = "Isotope ID of the gaseous species"

                    dt = h5py.special_dtype(vlen=str)
                    dset = h5py_helper.store_data(grp, 'LOCATION_LD', self._locations_ld._raw_paths,dtype=dt) # do not save the redirected paths.
                    dset.attrs['title'] = "Location of the line database files for each gas"

                    dt = h5py.special_dtype(vlen=str)
                    dset = h5py_helper.store_data(grp, 'LOCATION_PF', self._locations_pf._raw_paths,dtype=dt) # do not save the redirected paths.
                    dset.attrs['title'] = "Location of the partition function database files for each gas"

                    dt = h5py.special_dtype(vlen=str)
                    dset = h5py_helper.store_data(grp, 'LOCATION_CD', self._locations_cd._raw_paths,dtype=dt) # do not save the redirected paths.
                    dset.attrs['title'] = "Location of the pseudo-continuum database files for each gas"


                    dset = h5py_helper.store_data(grp, 'ISPACE', int(self.ISPACE))
                    dset.attrs['title'] = "Spectral units"
                    if self.ISPACE==WaveUnitEnum.Wavenumber_cm:
                        dset.attrs['units'] = 'Wavenumber / cm-1'
                    elif self.ISPACE==WaveUnitEnum.Wavelength_um:
                        dset.attrs['units'] = 'Wavelength / um'

                    dset = h5py_helper.store_data(grp, 'WAVE', self.WAVE)
                    if self.ISPACE==0:
                        dset.attrs['title'] = "Wavenumber array"
                        dset.attrs['units'] = 'cm-1'
                    elif self.ISPACE==0:
                        dset.attrs['title'] = "Wavelength array"
                        dset.attrs['units'] = 'um'
                    
                    mldp_grp = h5py_helper.ensure_grp(grp, 'MolLineDataParams', {'title':'Molecular line data parameters for each gas.'})
                    for igas in range(self.NGAS):
                        h5py_helper.write(
                            mldp_grp, 
                            self.LINE_DATA_PARAMS[igas], 
                            f'{igas}',
                            metadata = {
                                'lineshape' : {
                                    'title': 'Lineshape used when computing line absorption',
                                    'unit' : 'SpectroscopicLineProfileEnum',
                                    'description' : "0: VOIGT; 1: SUBLORENTZ_CO2_BROADENING; 2: VANVLECK_WEISSKOPF; 4: LORENTZ; 12: DOPPLER",
                                },
                                'wn_calc_window' : {
                                    'title' : 'Will perform full lineshape calculation within this distance of line center',
                                    'unit' : 'cm^{-1}',
                                },
                                'wn_approx_window' : {
                                    'title' : 'Will perform approximate lineshape calculation within this distance of line center',
                                    'unit' : 'cm^{-1}',
                                },
                                'amb_gas' : {
                                    'title' : 'Ambient gasses',
                                    'unit' : 'AmbientGasEnum',
                                },
                                's_min' : {
                                    'title' : 'Minimum line strength not included in continuum',
                                    'unit' : 'TODO',
                                },
                                's_floor' : {
                                    'title' : 'Minimum line strength included in calculation of line absorption',
                                    'unit' : 'TODO',
                                },
                                'isotopic_abundance' : {
                                    'title' : 'If present, abundance of the isotope. If not present (or shape=`None`) then is terrestrial abundance.',
                                    'unit' : 'NUMBER',
                                },
                                'include_pressure_shift' : {
                                    'title' : 'If "True" will include pressure shift of lines in calculation',
                                    'type' : 'bool',
                                },
                                'include_continuum' : {
                                    'title' : 'If `True` will include continuum in calculation',
                                    'type' : 'bool',
                                },
                                'include_lines' : {
                                    'title' : 'If `True` will include lines in calculation',
                                    'type' : 'bool',
                                },
                                'use_cache' : {
                                    'title' : 'If `True` will use cache to speed up repeated calculations (experimental)',
                                    'type' : 'bool',
                                },
                            }
                        )
    
    ######################################################################################################
    def read_hdf5(self,runname,inside_telluric=False):
        """
        Read the information about the Spectroscopy class from the HDF5 file

        @param runname: str
            Name of the Nemesis run
        """

        import h5py
        
        with h5py.File(runname+'.h5','r') as f:
            if inside_telluric is True:
                name = '/Telluric/Spectroscopy'
            else:
                name = '/Spectroscopy'

            #Checking if Spectroscopy exists
            e = name in f
            if e==False:
                raise ValueError('error :: Spectroscopy is not defined in HDF5 file')
            else:
                self.NGAS = h5py_helper.retrieve_data(f, name+'/NGAS', np.int32, default=0)
                self.ILBL = SpectralCalculationModeEnum(h5py_helper.retrieve_data(f, name+'/ILBL', np.int32))

                if self.NGAS>0:

                    if self.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_RUNTIME:

                        LOCATION_LD1 = h5py_helper.retrieve_data(f, name+'/LOCATION_LD', default=None)
                        if LOCATION_LD1 is None:
                            LOCATION_LD1 = []
                        else:
                            assert LOCATION_LD1.shape == (self.NGAS), 'error :: LOCATION_LD must be (NGAS) for ILBL=1 (LINE_BY_LINE_RUNTIME)'
                        LOCATION_LD = []
                        for igas in range(self.NGAS):
                            LOCATION_LD.append(LOCATION_LD1[igas].decode('ascii'))
                        self.LOCATION_LD = LOCATION_LD

                        LOCATION_PF1 = h5py_helper.retrieve_data(f, name+'/LOCATION_PF', default=None)
                        if LOCATION_PF1 is None:
                            LOCATION_PF = []
                            for igas in range(self.NGAS):
                                LOCATION_PF.append(default_pf_base)
                        else:
                            assert LOCATION_PF1.shape == (self.NGAS), 'error :: LOCATION_PF must be (NGAS) for ILBL=1 (LINE_BY_LINE_RUNTIME)'
                            LOCATION_PF = []
                            for igas in range(self.NGAS):
                                LOCATION_PF.append(LOCATION_PF1[igas].decode('ascii'))
                        self.LOCATION_PF = LOCATION_PF


                        LOCATION_CD1 = h5py_helper.retrieve_data(f, name+'/LOCATION_CD', default=None)
                        if LOCATION_CD1 is None:
                            LOCATION_CD = []
                            for igas in range(self.NGAS):
                                LOCATION_CD.append(self.LOCATION_LD[igas])
                        else:
                            assert LOCATION_CD1.shape == (self.NGAS), 'error :: LOCATION_CD must be (NGAS) for ILBL=1 (LINE_BY_LINE_RUNTIME)'
                            LOCATION_CD = []
                            for igas in range(self.NGAS):
                                LOCATION_CD.append(LOCATION_CD1[igas].decode('ascii'))
                        self.LOCATION_CD = LOCATION_CD


                        self.ID = np.array(f.get(name+'/ID'),dtype="int32")
                        self.ISO = np.array(f.get(name+'/ISO'),dtype="int32")
                        self.ISPACE = h5py_helper.retrieve_data(f, name+'/ISPACE', lambda x:  WaveUnitEnum(np.int32(x)))
                        self.WAVE = h5py_helper.retrieve_data(f, name+'/WAVE', np.array)
                        self.NWAVE = len(self.WAVE)
                        self.NG = None
                        self.G_ORD = None
                        self.DELG = None
                        
                        self.LINE_DATA_PARAMS = []
                        for igas in range(self.NGAS):
                            self.LINE_DATA_PARAMS.append(
                                h5py_helper.read(
                                    f, 
                                    MolLineDataParams,
                                    f'{name}/MolLineDataParams/{igas}', 
                                    attrs = None,
                                    mutators = {
                                        'lineshape' : lambda x: SpectroscopicLineProfileEnum(x),
                                        'amb_gas' : lambda x: tuple(ans.enum.AmbientGasEnum(z) for z in x.flat),
                                        'include_pressure_shift' : lambda x: True if x!=0 else False,
                                        'include_continuum' : lambda x: True if x!=0 else False,
                                        'include_lines' : lambda x: True if x!=0 else False,
                                        'use_cache' : lambda x: True if x!=0 else False,
                                    },
                                    defaults = {
                                        'isotopic_abundance' : None,
                                    }
                                )
                            )
                        
                        assert all(len(self.LINE_DATA_PARAMS[0].amb_gas) == len(x.amb_gas) for x in self.LINE_DATA_PARAMS), "For LINE_BY_LINE_RUNTIME. All LINE_DATA instances must have the same number of ambient gasses"
                        self.N_AMB_GASSES = len(self.LINE_DATA_PARAMS[0].amb_gas)
                        
                        self.LINE_DATA = []

                        for igas in range(self.NGAS):
                            pf_dbase, ld_dbase, pc_dbase = self.LOCATION_PF[igas], self.LOCATION_LD[igas], self.LOCATION_CD[igas]

                            self.LINE_DATA.append(
                                ans.LineData_0(
                                    self.ID[igas], #ID of the gas
                                    self.ISO[igas], #Isotope ID of the gas
                                    ambient_gasses = self.LINE_DATA_PARAMS[igas].amb_gas,
                                    LINE_DATABASE=ld_dbase,
                                    CONTINUUM_DATABASE=pc_dbase,   #Setting to None until error in LineData is fixed
                                    PARTITION_FUNCTION_DATABASE=pf_dbase,
                                    #cache=None,
                                )
                            )
                            self.LINE_DATA[igas].fetch_partition_fn() # May as well get this now as we will always want it
                        
                    else:
                        LOCATION1 = h5py_helper.retrieve_data(f, name+'/LOCATION', default=tuple())
                        if LOCATION1 is None:
                            LOCATION1 = []
                        LOCATION = ['']*self.NGAS
                        for igas in range(self.NGAS):
                            LOCATION[igas] = LOCATION1[igas].decode('ascii')
                        self.LOCATION = LOCATION
                        
                        #Reading the header information
                        self.read_header()
                    
    ######################################################################################################
    def read_lls(self, runname):
        """
        Read the .lls file and store the parameters into the Spectroscopy Class

        @param runname: str
            Name of the Nemesis run
        """
        
        # Read the RUNTIME version if applicable
        if self.ILBL == SpectralCalculationModeEnum.LINE_BY_LINE_RUNTIME:
            return self.read_lls_runtime(runname)
        
        # Otherwise read the normal version
        ngasact = len(open(archnemesis_resolve_path(runname+'.lls')).readlines(  ))

        #Opening .lls file
        f = open(archnemesis_resolve_path(runname+'.lls'),'r')
        strlta = [''] * ngasact
        for i in range(ngasact):
            s = f.readline().split()
            strlta[i] = s[0]
        
        for fpath in strlta:
            self.add_line_by_line_table(fpath)
        return

    def read_lls_runtime(self, runname):
        """
            Read the .lls file in RUNTIME format and store the parameters into the Spectroscopy Class

            RUNTIME format is as follows:
            ```
            WAVE <start> <stop> <step>
            DBASE_PF <path_to_partiton_function_database_file>
            DBASE_LD <path_to_line_data_database_file>
            DBASE_PC <path_to_continuum_data_database_file>
            LINESHAPE <iproc|lineshape_enum>
            WN_CALC_WINDOW <float>
            WN_APPROX_WINDOW <float>
            AMB_GAS <broad_gas_1> <broad_gas_2> ... <broad_gas_N>
            S_MIN <float>
            S_FLOOR <float>
            INCLUDE_PRESSURE_SHIFT True|False
            INCLUDE_CONTINUUM True|False
            INCLUDE_LINES True|False
            USE_CACHE True|False
            MOL <gas_1_id> <gas_1_iso_id> [<gas_1_abundance>]
            MOL <gas_2_id> <gas_2_iso_id> [<gas_2_abundance>]
            MOL ...
            MOL <gas_n_id> <gas_n_iso_id> [<gas_n_abundance>]
            END_BLOCK
            DBASE_PF <path_to_partiton_function_database_file>
            DBASE_LD <path_to_line_data_database_file>
            DBASE_PC <path_to_continuum_data_database_file>
            MOL <gas_n+1_id> <gas_n+1_iso_id> [<gas_n+1_abundance>]
            MOL <gas_n+2_id> <gas_n+2_iso_id> [<gas_n+2_abundance>]
            MOL ...
            MOL <gas_n+m_id> <gas_n+m_iso_id> [<gas_n+m_abundance>]
            END_BLOCK
            ...
            ```
            
            Comments are prefaced by the `#` character. 
            Lines with no printable characters are ignored.
            Omitted values take on the same values as the last set value (within a block, or defaults otherwise).
            I.e. values "flow downwards", so e.g. you only have to set `LINESHAPE` once at the top and all 
            subsequent `MOL` statements will use the specified `LINESHAPE` until it is set to something else.
            NOTE: Can only have ONE `WAVE` statement.
            
            ### DEFAULTS ###
                * `DBASE_XX` = Any previous `DBASE_XX` within the block. NOTE: at least one `DBASE_XX` must be defined per block.
                * `LINESHAPE` = `VOIGT`
                * `WN_CALC_WINDOW` = 25.0
                * `WN_APPROX_WINDOW` = 75.0
                * `AMB_GAS` = `AIR`
                * `S_MIN` = -1
                * `S_FLOOR` = 0.0
                * `INCLUDE_PRESSURE_SHIFT` = `True`
                * `INCLUDE_CONTINUUM` = `True`
                * `INCLUDE_LINES` = `True`
                * `USE_CACHE` = `True`
                * <gas_n_abundance> = `None`. I.e. Will use terrestrial abundances if not specified.

            @param runname: str
                Name of the Nemesis run
        """
        lls_fpath = f"./{runname}.lls"
        
        _wave_spec = None
        _wave_unit = None
        mol_dbase_specs : list[MolDatabaseSpecification] = []
        mol_linedata_params : list[MolLineDataParams] = []
        
        current_dbase = None
        current_pf_dbase = None
        current_line_data_dbase = None
        current_continuum_dbase = None
        current_lineshape = SpectroscopicLineProfileEnum.VOIGT
        current_wn_calc_window = 25.0
        current_wn_approx_window = 75.0
        current_amb_gas = [ans.enum.AmbientGasEnum.AIR]
        current_s_min = -1
        current_s_floor = 0
        current_include_pressure_shift = True
        current_include_continuum = True
        current_include_lines = True
        current_use_cache = True
        
        
        with open(archnemesis_resolve_path(lls_fpath), 'r') as f:
            for aline in f:
                aline = aline.split('#', maxsplit=1)[0].strip() # Comments are prefaced by `#` characters, remove them and any trailing whitespace
                if len(aline) == 0 or aline.isspace(): # skip any empty lines
                    continue
                
                if aline.startswith('WAVE'):
                    if aline.startswith('WAVE_UNIT'):
                        if _wave_unit is not None:
                            raise RuntimeError('Cannot have more than one WAVE_UNIT entry.')
                        x = aline.split(maxsplit=1)[1]
                        if x in [x.name for x in ans.enum.WaveUnitEnum.Wavenumber_cm]:
                            _wave_unit = ans.enum.WaveUnitEnum.Wavenumber_cm[x]
                        else:
                            _wave_unit = ans.enum.WaveUnitEnum.Wavenumber_cm(int(x))
                    else:
                        if _wave_spec is not None:
                            raise RuntimeError('Cannot have more than one WAVE entry.')
                        _wave_spec = tuple(float(x) for x in aline.split()[1:])
                
                elif aline.startswith('DBASE'):
                    current_dbase = aline.split(maxsplit=1)[1]
                    if aline.startswith('DBASE_PF'):
                        current_pf_dbase = current_dbase
                    elif aline.startswith('DBASE_LD'):
                        current_line_data_dbase = current_dbase
                    elif aline.startswith('DBASE_PC'):
                        current_continuum_dbase = current_dbase
                    else:
                        raise RuntimeError(f'When reading "{lls_fpath}", encountered unknown keyword `{aline.split(maxsplit=1)[0]}`')
                
                elif aline.startswith('LINESHAPE'):
                    _x = aline.split(maxsplit=1)[1]
                    current_lineshape = SpectroscopicLineProfileEnum[_x] if _x in [z.name for z in SpectroscopicLineProfileEnum] else SpectroscopicLineProfileEnum(int(_x))
                
                elif aline.startswith('WN_CALC_WINDOW'):
                    current_wn_calc_window = float(aline.split(maxsplit=1)[1])
                
                elif aline.startswith('WN_APPROX_WINDOW'):
                    current_wn_approx_window = float(aline.split(maxsplit=1)[1])
                
                elif aline.startswith('AMB_GAS'):
                    current_amb_gas = tuple(ans.enum.AmbientGasEnum[x] if x in [y.name for y in ans.enum.AmbientGasEnum] else ans.enum.AmbientGasEnum(int(x)) for x in aline.split()[1:])
                
                elif aline.startswith('S_MIN'):
                    current_s_min = float(aline.split(maxsplit=1)[1])
                
                elif aline.startswith('S_FLOOR'):
                    current_s_floor = float(aline.split(maxsplit=1)[1])
                
                elif aline.startswith('INCLUDE_PRESSURE_SHIFT'):
                    _x = aline.split(maxsplit=1)[1]
                    if _x.upper() in ('TRUE','T'):
                        current_include_pressure_shift = True
                    elif _x.upper() in ('FALSE','F'):
                        current_include_pressure_shift = False
                    else:
                        try:
                            _y = int(_x)
                        except Exception as e:
                            raise RuntimeError(f'When reading "{lls_fpath}", cannot convert value of keyword "{aline.split(maxsplit=1)[0]}" to True or False') from e
                        else:
                            current_include_pressure_shift = False if _y == 0 else True
                
                elif aline.startswith('INCLUDE_CONTINUUM'):
                    _x = aline.split(maxsplit=1)[1]
                    if _x.upper() in ('TRUE','T'):
                        current_include_continuum = True
                    elif _x.upper() in ('FALSE','F'):
                        current_include_continuum = False
                    else:
                        try:
                            _y = int(_x)
                        except Exception as e:
                            raise RuntimeError(f'When reading "{lls_fpath}", cannot convert value of keyword "{aline.split(maxsplit=1)[0]}" to True or False') from e
                        else:
                            current_include_continuum = False if _y == 0 else True
                
                elif aline.startswith('INCLUDE_LINES'):
                    _x = aline.split(maxsplit=1)[1]
                    if _x.upper() in ('TRUE','T'):
                        current_include_lines = True
                    elif _x.upper() in ('FALSE','F'):
                        current_include_lines = False
                    else:
                        try:
                            _y = int(_x)
                        except Exception as e:
                            raise RuntimeError(f'When reading "{lls_fpath}", cannot convert value of keyword "{aline.split(maxsplit=1)[0]}" to True or False') from e
                        else:
                            current_include_lines = False if _y == 0 else True
                
                elif aline.startswith('USE_CACHE'):
                    _x = aline.split(maxsplit=1)[1]
                    if _x.upper() in ('TRUE','T'):
                        current_use_cache = True
                    elif _x.upper() in ('FALSE','F'):
                        current_use_cache = False
                    else:
                        try:
                            _y = int(_x)
                        except Exception as e:
                            raise RuntimeError(f'When reading "{lls_fpath}", cannot convert value of keyword "{aline.split(maxsplit=1)[0]}" to True or False') from e
                        else:
                            current_use_cache = False if _y == 0 else True
                
                elif aline.startswith('MOL'):
                    # Assume "MOL_NAME ISO_ID [abundance]" or "MOL_ID ISO_ID [abundance]" for each line
                    parts = aline.split(maxsplit=4)
                    if len(parts) < 3:
                        raise RuntimeError(f'RUNTIME format .lls file "{lls_fpath}", `MOL` keyword must have 2 or 3 arguments `<mol_id> <iso_id> [<abundance>]')
                    
                    mol_id = mol_id if ((mol_id := ans.Data.gas_data.gas_id.get(parts[1], None)) is not None) else int(parts[1])
                    iso_id = int(parts[2])
                    
                    if len(parts) >= 4:
                        abundance = float(parts[4]) if len(parts) == 4 else np.array([float(x) for x in parts[4:]], dtype=float)
                        if (abundance < 0) or (abundance > 1):
                            raise ValueError(f'RUNTIME format .lls file "{lls_fpath}". `MOL` keyword optional <abundance> parameter must be between 0 and 1.')
                    else:
                        abundance = None
                    
                    # Ensure we have at least one database file
                    if current_dbase is None:
                        raise RuntimeError(f'RUNTIME format .lls file "{lls_fpath}" must have at least one path to a database file')
                    
                    #print(f'TESTING: {aline=}')
                    #print(f'TESTING: {parts=}')
                    #print(f'TESTING: {mol_id=} {iso_id=} {abundance=}')
                    
                    # Add `mol_descriptor` to list of known molecules
                    mol_dbase_specs.append(
                        MolDatabaseSpecification(
                            mol_id = mol_id,
                            iso_id = iso_id,
                            
                            pf_dbase = current_pf_dbase if current_pf_dbase is not None else current_dbase,
                            line_data_dbase = current_line_data_dbase if current_line_data_dbase is not None else current_dbase,
                            continuum_dbase = current_continuum_dbase if current_continuum_dbase is not None else current_dbase,
                        )
                    )
                    
                    # Add default LINEDATA values
                    mol_linedata_params.append(
                        MolLineDataParams(
                            lineshape = current_lineshape,
                            wn_calc_window = current_wn_calc_window,
                            wn_approx_window = current_wn_approx_window,
                            amb_gas = tuple(current_amb_gas),
                            s_min = current_s_min,
                            s_floor = current_s_floor,
                            isotopic_abundance = abundance,
                            include_pressure_shift = current_include_pressure_shift,
                            include_continuum = current_include_continuum,
                            include_lines = current_include_lines,
                            use_cache = current_use_cache,
                        )
                    )
                
                elif aline == 'END_BLOCK': # output the current block and reset the state to read a new block, must come before `in_gaslist_flag` is used
                    # Reset to defaults
                    current_dbase = None
                    current_pf_dbase = None
                    current_line_data_dbase = None
                    current_continuum_dbase = None
                    current_lineshape = SpectroscopicLineProfileEnum.VOIGT
                    current_wn_calc_window = 25.0
                    current_wn_approx_window = 75.0
                    current_amb_gas = [ans.enum.AmbientGasEnum.AIR]
                    current_s_min = -1
                    current_s_floor = 0
                    current_include_pressure_shift = True
                    current_include_continuum = True
                    current_include_lines = True
                    current_use_cache = True
                    
                
                    
                else: # no known task for keyword
                    raise RuntimeError(f'When reading "{lls_fpath}" encountered unknown keyword `{aline.split(maxsplit=1)[0]}`')
        
        # Now we have populated `_id`, `_iso`, `_locations`, etc. so now assign them
        #print(f'TESTING: {_id=}')
        #print(f'TESTING: {_iso=}')
        #print(f'TESTING: {_locations=}')
        
        if _wave_spec is None:
            raise RuntimeError('WAVE entry is required in .lls RUNTIME format')
        if _wave_unit is None:
            _lgr.warning('WAVE_UNIT not specified assuming wavenumbers in (cm^{-1})')
            _wave_unit = ans.enum.WaveUnitEnum.Wavenumber_cm
        
        waves = np.arange(*_wave_spec, dtype=float)
        
        for i in range(len(mol_dbase_specs)):
            mol_dbs = mol_dbase_specs[i]
            mol_ldp = mol_linedata_params[i]
            
            self.add_line_by_line_runtime(
                mol_id = mol_dbs.mol_id,
                iso_id = mol_dbs.iso_id,
                waves = waves ,
                fpath_ld = ans.Data.path_data.archnemesis_resolve_path(mol_dbs.line_data_dbase), 
                fpath_pf = ans.Data.path_data.archnemesis_resolve_path(mol_dbs.pf_dbase), 
                fpath_pc = ans.Data.path_data.archnemesis_resolve_path(mol_dbs.continuum_dbase),
                wave_unit = _wave_unit,
                mol_line_data_params = mol_ldp,
            )
        
        return

    ######################################################################################################
    def read_kls(self, runname):
        """
        Read the .kls file and store the parameters into the Spectroscopy Class

        @param runname: str
            Name of the Nemesis run
        """
        
        ngasact = len(open(archnemesis_resolve_path(runname+'.kls')).readlines(  ))

        #Opening file
        f = open(runname+'.kls','r')
        strkta = [''] * ngasact
        for i in range(ngasact):
            s = f.readline().split()
            strkta[i] = s[0]

        for fpath in strkta:
            self.add_k_table(fpath)

    ######################################################################################################
    def read_header(self):
        """
        Given the LOCATION of the look-up tables, reads the header information
        """
        
        _lgr.warning(f'{self.NGAS=} {self.LOCATION=}')
        if self.NGAS>0:

            if self.ILBL==SpectralCalculationModeEnum.K_TABLES:

                #Getting the extension of the look-up tables to see whether they are in HDF5 or binary formats
                ext = np.zeros(self.NGAS,dtype='int32')
                for i in range(self.NGAS):
                    tablex = self.LOCATION[i]
                    extx = tablex[len(tablex)-3:len(tablex)]
                    if extx=='kta':
                        ext[i] = 0
                    elif extx=='.h5':
                        ext[i] = 1
                    else:
                        raise ValueError('error in read_header :: The extention of the look-up tables must be .kta or .h5')
                
                if len(np.unique(ext)) != 1:
                    raise ValueError('error in read_header:: all look-up tables must be defined in the same format (with same extension)')
                    
                extx = np.unique(ext)[0]
                
                if extx==0:

                    #Now reading the head of the binary files included in the .kls file
                    nwavekta = np.zeros(self.NGAS,dtype='int')
                    npresskta = np.zeros(self.NGAS,dtype='int')
                    ntempkta = np.zeros(self.NGAS,dtype='int')
                    ngkta = np.zeros(self.NGAS,dtype='int')
                    gasIDkta = np.zeros(self.NGAS,dtype='int')
                    isoIDkta = np.zeros(self.NGAS,dtype='int')
                    for i in range(self.NGAS):
                        nwave,wavekta,fwhmk,npress,ntemp,ng,gasID,isoID,g_ord,del_g,presslevels,templevels = read_ktahead(self.LOCATION[i])
                        nwavekta[i] = nwave
                        npresskta[i] = npress
                        ntempkta[i] = ntemp
                        ngkta[i] = ng
                        gasIDkta[i] = gasID
                        isoIDkta[i] = isoID

                    if len(np.unique(nwavekta)) != 1:
                        raise ValueError('error :: Number of wavenumbers in all .kta files must be the same')
                    if len(np.unique(npresskta)) != 1:
                        raise ValueError('error :: Number of pressure levels in all .kta files must be the same')
                    if len(np.unique(ntempkta)) != 1:
                        raise ValueError('error :: Number of temperature levels in all .kta files must be the same')
                    if len(np.unique(ngkta)) != 1:
                        raise ValueError('error :: Number of g-ordinates in all .kta files must be the same')

                    self.ID = gasIDkta
                    self.ISO = isoIDkta
                    self.NP = npress
                    self.NT = ntemp
                    self.PRESS = presslevels
                    self.TEMP = templevels
                    self.NWAVE = nwave
                    self.NG = ng
                    self.DELG = del_g
                    self.G_ORD = g_ord
                    self.FWHM = fwhmk
                    self.WAVE = wavekta
                    
                else:
                    
                    raise ValueError('error in read_header:: HDF5 correlated-k look-up tables have not yet been implemented')

            elif self.ILBL==SpectralCalculationModeEnum.LINE_BY_LINE_TABLES:

                #Getting the extension of the look-up tables to see whether they are in HDF5 or binary formats
                ext = np.zeros(self.NGAS,dtype='int32')
                for i in range(self.NGAS):
                    tablex = self.LOCATION[i]
                    extx = tablex[len(tablex)-3:len(tablex)]
                    if extx=='lta':
                        ext[i] = 0
                    elif extx=='.h5':
                        ext[i] = 1
                    else:
                        raise ValueError('error in read_header :: The extention of the look-up tables must be .lta or .h5')
                
                if len(np.unique(ext)) != 1:
                    raise ValueError('error in read_header :: all look-up tables must be defined in the same format (with same extension)')
                    
                extx = np.unique(ext)[0]

                if extx==0:
                    
                    self.ONLINE = False  #With .lta tables we read them and store them on memory
                    
                    #Now reading the head of the binary files included in the .lls file
                    nwavelta = np.zeros(self.NGAS,dtype='int')
                    npresslta = np.zeros(self.NGAS,dtype='int')
                    ntemplta = np.zeros(self.NGAS,dtype='int')
                    gasIDlta = np.zeros(self.NGAS,dtype='int')
                    isoIDlta = np.zeros(self.NGAS,dtype='int')
                    for i in range(self.NGAS):
                        nwave,vmin,delv,npress,ntemp,gasID,isoID,presslevels,templevels = read_ltahead(self.LOCATION[i])
                        nwavelta[i] = nwave
                        npresslta[i] = npress
                        ntemplta[i] = ntemp
                        gasIDlta[i] = gasID
                        isoIDlta[i] = isoID

                    if len(np.unique(nwavelta)) != 1:
                        raise ValueError('error in read_header :: Number of wavenumbers in all .lta files must be the same')
                    if len(np.unique(npresslta)) != 1:
                        raise ValueError('error in read_header :: Number of pressure levels in all .lta files must be the same')
                    if len(np.unique(ntemplta)) != 1:
                        raise ValueError('error in read_header :: Number of temperature levels in all .lta files must be the same')

                    self.ID = gasIDlta
                    self.ISO = isoIDlta
                    self.NP = npress
                    self.NG = 1
                    self.G_ORD = np.array([0.])
                    self.DELG = np.array([1.0])
                    self.NT = ntemp
                    self.PRESS = presslevels
                    self.TEMP = templevels
                    self.NWAVE = nwave

                    vmax = vmin + delv * (nwave-1)
                    wavelta = np.linspace(vmin,vmax,nwave)
                    #wavelta = np.round(wavelta,5)
                    self.WAVE = wavelta
                    
                elif extx==1:
                    
                    self.ONLINE = True   #With .h5 tables we read them online when making the calculations
                    
                    #Now reading the head of the HDF5 files
                    nwavelta = np.zeros(self.NGAS,dtype='int')
                    npresslta = np.zeros(self.NGAS,dtype='int')
                    ntemplta = np.zeros(self.NGAS,dtype='int')
                    gasIDlta = np.zeros(self.NGAS,dtype='int')
                    isoIDlta = np.zeros(self.NGAS,dtype='int')
                    for i in range(self.NGAS):
                        ilbl,wave,npress,ntemp,gasID,isoID,presslevels,templevels = read_header_lta_hdf5(self.LOCATION[i])
                        if ilbl!=SpectralCalculationModeEnum.LINE_BY_LINE_TABLES:
                            raise ValueError('error :: ILBL in look-up tables must be the same as in Spectroscopy class')
                        nwavelta[i] = len(wave)
                        npresslta[i] = npress
                        ntemplta[i] = ntemp
                        gasIDlta[i] = gasID
                        isoIDlta[i] = isoID
                        
                    if len(np.unique(nwavelta)) != 1:
                        raise ValueError('error in read_header :: Number of wavenumbers in all look-up tables must be the same')
                    if len(np.unique(npresslta)) != 1:
                        raise ValueError('error in read_header :: Number of pressure levels in all look-up tables must be the same')
                    if len(np.unique(ntemplta)) != 1:
                        raise ValueError('error in read_header :: Number of temperature levels in all look-up tables must be the same')
                    
                    self.ID = gasIDlta
                    self.ISO = isoIDlta
                    self.NP = npress
                    self.NG = 1
                    self.G_ORD = np.array([0.])
                    self.DELG = np.array([1.0])
                    self.NT = ntemp
                    self.PRESS = presslevels
                    self.TEMP = templevels
                    self.NWAVE = len(wave)
                    self.WAVE = wave
        else:
            self.ID = np.zeros((0,),dtype=int)
            self.ISO = np.zeros((0,),dtype=int)

    ######################################################################################################
    def read_tables(self, wavemin=0., wavemax=1.0e10, wavedelta=1.0):
        """
        Reads the .kta or .lta tables and stores the results into this class
        
        In the case that the look-up tables are stored in HDF5 format to be read online, 
        we just constrain the size of the wavelength array

        Optional parameters
        -----------------------
        @param wavemin: real
            Minimum wavenumber (cm-1) or wavelength (um)
        @param wavemax: real
            Maximum wavenumber (cm-1) or wavelength (um)
        @param wavedelta: real
            Wave step wavenumber (cm-1) or wavelength (um) if `self.WAVE` is not defined
        """
        
        _lgr.info('Reading tables')
        
        if self.ILBL==SpectralCalculationModeEnum.LINE_BY_LINE_RUNTIME:

            if not hasattr(self, 'LINE_DATA'):
                raise AttributeError('Line-by-line RUNTIME calculation requires `LINE_DATA` attribute to already be created when reading tables.')
            
            _lgr.info('RUNTIME calculation is loading desired wavenumber range from databases')
            self.NG = 1
            self.G_ORD = np.array([0.])
            self.DELG = np.array([1.0])
            
            for igas in range(len(self.ID)):
                _lgr.info(f'Reading table {self.LOCATION_LD[igas]=} {wavemin=} {wavemax=}')
                self.LINE_DATA[igas].set_params(
                    vmin = wavemin, 
                    vmax = wavemax,
                    wave_unit = self.ISPACE,
                    s_min = self.LINE_DATA_PARAMS[igas].s_min,
                ).fetch_linedata()

            return
        
        if self.LOCATION is None:
            raise ValueError('error in Spectroscopy.read_tables() :: LOCATION is not defined')

        if self.WAVE is None:
            #In this case the headers have not been read so we need to read them
            self.read_header()

        iwl = np.searchsorted(self.WAVE, wavemin, side='right') - 1
        if iwl < 0:
            iwl = 0

        iwh = np.searchsorted(self.WAVE, wavemax, side='left')
        if iwh >= self.NWAVE:
            iwh = self.NWAVE - 1

        wave1 = self.WAVE[iwl:iwh + 1]
        self.NWAVE = len(wave1)
        self.WAVE = wave1

        if self.ONLINE==False:
            #Tables must be read and stored on memory

            #Using the tables already read by this process, if the same tables and wavelengths were requested before
            key = _table_cache_key(self.ILBL, self.LOCATION[:self.NGAS], self.WAVE)   #the tables read are the first NGAS
            if TABLE_CACHE_ENABLED and key in _TABLE_CACHE:
                _lgr.info('Using look-up tables already read by this process')
                self.edit_K(_TABLE_CACHE[key])
                return

            if self.ILBL==SpectralCalculationModeEnum.K_TABLES: #K-tables

                kstore = np.zeros([self.NWAVE,self.NG,self.NP,self.NT,self.NGAS])
                for igas in range(self.NGAS):
                    _lgr.info(f'Reading table {self.LOCATION[igas]=} {wavemin=} {wavemax=}')
                    gasID,isoID,nwave,wave,fwhm,ng,g_ord,del_g,npress,presslevels,ntemp,templevels,k_g = read_ktable(self.LOCATION[igas],self.WAVE.min(),self.WAVE.max())
                    kstore[:,:,:,:,igas] = k_g[:,:,:,:]
                self.edit_K(kstore)


            elif self.ILBL==SpectralCalculationModeEnum.LINE_BY_LINE_TABLES: #LBL-tables
                kstore = np.zeros([self.NWAVE,self.NP,abs(self.NT),self.NGAS])
                for igas in range(self.NGAS):
                    _lgr.info(f'Reading table {self.LOCATION[igas]=} {wavemin=} {wavemax=}')
                    npress,ntemp,gasID,isoID,presslevels,templevels,nwave,wave,k = read_lbltable(self.LOCATION[igas],self.WAVE.min(),self.WAVE.max())
                    kstore[:,:,:,igas] = k[:,:,:]
                self.edit_K(kstore)

            else:
                raise ValueError('error in Spectroscopy :: ILBL must be either 0 (K-tables) or 2 (LBL-tables)')

            if TABLE_CACHE_ENABLED:
                if len(_TABLE_CACHE) >= _TABLE_CACHE_MAXSIZE:
                    _TABLE_CACHE.pop(next(iter(_TABLE_CACHE)))   #removing the oldest entry
                self.K.setflags(write=False)
                _TABLE_CACHE[key] = self.K

    ######################################################################################################
    def optimise_tables(self, Measurement, IGEOM=0, apply_doppler=True):
        """
        Optimise the spectral points of the absorption coefficients or k-coefficients based on 
        the spectral points of the measurements to be fitted

        Parameters
        -----------------------
        @param Measurement: class
            The Measurement class containing the spectral points to be fitted
        
            
        Optional parameters
        -----------------------
        @param IGEOM: int
            The geometry index of the measurement to be fitted (default=0)
        @param apply_doppler: bool
            Whether to apply the Doppler shift for calculating the required wavelength range (default=True)
        """

        #Calculating the optimised wavelength array
        #############################################################

        iwaves = [] #Indices of the spectral points to keep
        if Measurement.FWHM != 0.0:

            
            for iconv in range(len(Measurement.NFIL)):

                wavemin = Measurement.VFIL[0,iconv]
                wavemax = Measurement.VFIL[Measurement.NFIL[iconv]-1,iconv]

                if apply_doppler==True:
                    wavemin = Measurement.invert_doppler_shift(wavemin)
                    wavemax = Measurement.invert_doppler_shift(wavemax)

                iwl = np.where( (self.WAVE>=wavemin) & (self.WAVE<=wavemax) )[0]
                iwaves.append(iwl)

            iwaves = np.unique(np.concatenate(iwaves))

        if Measurement.FWHM == 0.0:

            for iconv in range(Measurement.NCONV[IGEOM]):

                if apply_doppler==True:
                    wavex = Measurement.invert_doppler_shift(Measurement.VCONV[iconv,IGEOM])
                else:
                    wavex = Measurement.VCONV[iconv,IGEOM]

                iwl = np.searchsorted(self.WAVE, wavex, side='right') - 1
                if iwl < 0:
                    iwl = 0

                iwh = np.searchsorted(self.WAVE, wavex, side='left')
                if iwh >= self.NWAVE:
                    iwh = self.NWAVE - 1

                iwaves.append(iwl)
                iwaves.append(iwh)

        iwaves = np.unique(iwaves)
        iwaves = np.sort(iwaves)

        #Updating parameters in class
        ######################################################

        if self.ILBL!=SpectralCalculationModeEnum.LINE_BY_LINE_RUNTIME:

            self.NWAVE = len(iwaves)
            self.WAVE = self.WAVE[iwaves]

            if self.ONLINE is False:
                #Tables must be read and stored on memory
                if self.ILBL==SpectralCalculationModeEnum.K_TABLES: #K-tables
                    self.edit_K(self.K[iwaves,:,:,:,:])
                elif self.ILBL==SpectralCalculationModeEnum.LINE_BY_LINE_TABLES: #LBL-tables
                    self.edit_K(self.K[iwaves,:,:,:])
                else:
                    raise ValueError('error in Spectroscopy :: ILBL must be either 0 (K-tables) or 2 (LBL-tables)')


    ######################################################################################################
    def write_table_hdf5(self,ID,ISO,filename):
        """
        Write information on the look-up tables loaded in the Spectroscopy class into an HDF5 file
        
        Inputs
        ------
        
        ID :: Radtran ID of the table to write
        ISO :: Radtran isotope ID of the table to write
        filename :: Name of the look-up table file (without .h5)
        """
        
        import h5py
        
        #Identifying the location of the gas in the Spectroscopy class
        igas = np.where( (self.ID==ID) & (self.ISO==ISO) )[0]
        if len(igas)==0:
            raise ValueError('error in write_table_hdf5 :: The specified gas is not defined in the Spectroscopy class')
        elif len(igas)>1:
            raise ValueError('error in write_table_hdf5 :: The specified gas is defined more than once in the Spectroscopy class')
        igas = igas[0]

        
        if self.ILBL==SpectralCalculationModeEnum.LINE_BY_LINE_TABLES:
            
            if os.path.exists(filename+'.h5')==True:
                os.remove(filename+'.h5')
            
            with h5py.File(filename+'.h5','w') as f:
            
                #Writing the header information
                dset = h5py_helper.store_data(f, 'ILBL', data=self.ILBL)
                dset.attrs['title'] = "Spectroscopy calculation type"
                if self.ILBL==SpectralCalculationModeEnum.K_TABLES:
                    dset.attrs['type'] = 'Correlated-k pre-tabulated look-up tables'
                elif self.ILBL==SpectralCalculationModeEnum.LINE_BY_LINE_TABLES:
                    dset.attrs['type'] = 'Line-by-line pre-tabulated look-up tables'
                else:
                    raise ValueError('error :: ILBL must be 0 or 2')
                    
                dset = h5py_helper.store_data(f, 'ID', data=ID)
                dset.attrs['title'] = "ID of the gaseous species"

                dset = h5py_helper.store_data(f, 'ISO', data=ISO)
                dset.attrs['title'] = "Isotope ID of the gaseous species"
                
                dset = h5py_helper.store_data(f, 'WAVE', data=self.WAVE)
                dset.attrs['title'] = "Spectral points at which the cross sections are defined"
                
                dset = h5py_helper.store_data(f, 'NP', data=self.NP)
                dset.attrs['title'] = "Number of pressure levels at which the look-up table is tabulated"
                
                dset = h5py_helper.store_data(f, 'NT', data=self.NT)
                dset.attrs['title'] = "Number of temperature levels at which the look-up table is tabulated"
                
                dset = h5py_helper.store_data(f, 'PRESS', data=self.PRESS)
                dset.attrs['title'] = "Pressure levels at which the look-up table is tabulated / atm"
                
                dset = h5py_helper.store_data(f, 'TEMP', data=self.TEMP)
                dset.attrs['title'] = "Temperature levels at which the look-up table is tabulated / K"
                
                #Writing the coefficients
                dset = h5py_helper.store_data(f, 'K', data=self.K[:,:,:,igas])
                dset.attrs['title'] = "Tabulated cross sections / cm2 multiplied by a factor of 1.0 x 10^20"
            
        else:
            
            raise ValueError('error in write_table_hdf5 :: selected ILBL has not been implemented yet (only ILBL=2 is currently working)')

    ######################################################################################################
    def calc_klblg(self,npoints,press,temp,MakePlot=False,return_dlnp=False):
        """
        Calculate the absorption coefficient at a given pressure and temperature
        looking at pre-tabulated line-by-line tables (assumed to be already stored in this class)

        Input parameters
        -------------------
        @param npoints: int
            Number of p-T points at which to calculate the cross sections
        @param press: 1D array
            Pressure levels (atm)
        @param temp: 1D array
            Temperature levels (K)

        Optional parameters
        ---------------------
        @param wavemin: real
            Minimum wavenumber (cm-1) or wavelength (um)
        @param wavemax: real
            Maximum wavenumber (cm-1) or wavelength (um)


        Outputs
        ---------

        K(NWAVE,NPOINTS,NGAS) :: Absorption cross sections of each gas in each p-T point
        dKdT(NWAVE,NPOINTS,NGAS) :: Rate of change of the absorption cross section with temperature for each gas in each p-T point
        dKdlnP(NWAVE,NPOINTS,NGAS) :: Rate of change of the absorption cross section with ln(pressure) (only if
                                      return_dlnp; zero where the pressure is outside the table and clamped)

        """

        #Interpolating to the correct pressure and temperature
        ########################################################

        #K (NWAVE,NP,NT,NGAS)

        PRESS = np.log(self.PRESS)
        TEMP = self.TEMP
        kgood = np.zeros([self.NWAVE,npoints,self.NGAS])
        dkgooddT = np.zeros([self.NWAVE,npoints,self.NGAS])
        dkgooddlnp = np.zeros([self.NWAVE,npoints,self.NGAS])
        for ipoint in range(npoints):
            p_l = np.log(press[ipoint])
            p_clamped = (p_l < np.min(PRESS)) or (p_l > np.max(PRESS))
            if p_l < np.min(PRESS):
                p_l = np.min(PRESS)
            if p_l > np.max(PRESS):
                p_l = np.max(PRESS)

            t_l = temp[ipoint]

            ip = np.searchsorted(PRESS, p_l) - 1
            if ip < 0:
                ip = 0
            if ip >= len(PRESS) - 1:
                ip = len(PRESS) - 2

            v = (p_l - PRESS[ip]) / (PRESS[ip + 1] - PRESS[ip])


            if self.NT < 0:
                Tn = TEMP[ip]
                Tn2 = TEMP[ip + 1]
            else:
                Tn = TEMP
                Tn2 = TEMP
            
            #Clamping the temperature to the range tabulated at each pressure level (as in get_klblg.f)
            t1 = min(max(t_l, Tn[0]), Tn[-1])
            t2 = min(max(t_l, Tn2[0]), Tn2[-1])
            
            it1 = np.searchsorted(Tn, t1) - 1
            if it1 < 0:
                it1 = 0
            if it1 >= len(Tn)-1:
                it1 = len(Tn)-2
            u1 = (t1-Tn[it1])/(Tn[it1+1]-Tn[it1])
            du1dt = 1./(Tn[it1+1]-Tn[it1]) if t1 == t_l else 0.0   #No dependence on temperature where it is clamped
            
            it2 = np.searchsorted(Tn2, t2) - 1
            if it2 < 0:
                it2 = 0
            if it2 >= len(Tn2)-1:
                it2 = len(Tn2)-2
            u2 = (t2-Tn2[it2])/(Tn2[it2+1]-Tn2[it2])
            du2dt = 1./(Tn2[it2+1]-Tn2[it2]) if t2 == t_l else 0.0
            
            klo1 = np.zeros((self.NWAVE,self.NGAS))
            klo2 = np.zeros((self.NWAVE,self.NGAS))
            khi1 = np.zeros((self.NWAVE,self.NGAS))
            khi2 = np.zeros((self.NWAVE,self.NGAS))
            
            if self.K is not None:
                #In this case the look-up tables are stored in memory
            
                klo1[:,:] = self.K[:,ip,it1,:]
                klo2[:,:] = self.K[:,ip,it1+1,:]
                khi1[:,:] = self.K[:,ip+1,it2,:]
                khi2[:,:] = self.K[:,ip+1,it2+1,:]
                
            else:
                
                #In this case the look-up tables are not stored in memory and need to be read online    
                #It is assumed that in this case they are HDF5 tables            
                import h5py
                
                for igas in range(self.NGAS):
                    
                    with h5py.File(self.LOCATION[igas],'r') as f:
                        kfile = f['K']
                        wave = f['WAVE']
                        
                        #Creating new array to make sure it matches the resolution of self.WAVE
                        vmin = np.round(np.float64(wave[0]), decimals=7)
                        delv = np.round(np.float64(wave[1] - wave[0]), decimals=7)
                        nwave = len(wave)
                        vmax = delv*(nwave-1) + vmin
                        wave = np.linspace(vmin,vmax,nwave)
                        
                        #Calculating the wavelengths to read
                        iwl = np.searchsorted(np.array(wave), np.min(self.WAVE), side='right') - 1
                        if iwl < 0:
                            iwl = 0

                        iwh = np.searchsorted(np.array(wave), np.max(self.WAVE), side='left')
                        if iwh >= nwave:
                            iwh = nwave - 1
                        
                        klo1[:,igas] = kfile[iwl:iwh+1,ip,it1,0]
                        klo2[:,igas] = kfile[iwl:iwh+1,ip,it1+1,0]
                        khi1[:,igas] = kfile[iwl:iwh+1,ip+1,it2,0]
                        khi2[:,igas] = kfile[iwl:iwh+1,ip+1,it2+1,0]
                        
            #Interpolating to get the k-coefficients at desired p-T
            igood = np.where( (klo1>0.0) & (klo2>0.0) & (khi1>0.0) & (khi2>0.0) )
            
            kgood[igood[0],ipoint,igood[1]] = (1.0-v)*(1.0-u1)*np.log(klo1[igood[0],igood[1]])\
                                                  + v*(1.0-u2)*np.log(khi1[igood[0],igood[1]])\
                                                        + v*u2*np.log(khi2[igood[0],igood[1]])\
                                                  + (1.0-v)*u1*np.log(klo2[igood[0],igood[1]])
            
                                    
            kgood[igood[0],ipoint,igood[1]] = np.exp(kgood[igood[0],ipoint,igood[1]])
            
            dxdt =  -np.log(klo1[igood[0],igood[1]])*(1.0-v)*du1dt\
                    -np.log(khi1[igood[0],igood[1]])*v*du2dt\
                    +np.log(khi2[igood[0],igood[1]])*v*du2dt\
                    +np.log(klo2[igood[0],igood[1]])*(1.0-v)*du1dt
            
            
            dkgooddT[igood[0],ipoint,igood[1]] = kgood[igood[0],ipoint,igood[1]] * dxdt
            if return_dlnp and not p_clamped:
                dxdp = (-np.log(klo1[igood[0],igood[1]])*(1.0-u1) - np.log(klo2[igood[0],igood[1]])*u1
                        + np.log(khi1[igood[0],igood[1]])*(1.0-u2) + np.log(khi2[igood[0],igood[1]])*u2) / (PRESS[ip+1]-PRESS[ip])
                dkgooddlnp[igood[0],ipoint,igood[1]] = kgood[igood[0],ipoint,igood[1]] * dxdp
            

            ibad = np.where( (klo1<=0.0) | (klo2<=0.0) | (khi1<=0.0) | (khi2<=0.0) )   #Linear interpolation if any corner is zero
            
            kgood[ibad[0],ipoint,ibad[1]] = (1.0-v)*(1.0-u1)*(klo1[ibad[0],ibad[1]])\
                                                  + v*(1.0-u2)*(khi1[ibad[0],ibad[1]])\
                                                        + v*u2*(khi2[ibad[0],ibad[1]])\
                                                  + (1.0-v)*u1*(klo2[ibad[0],ibad[1]])

            dxdt =  -klo1[ibad[0],ibad[1]]*(1.0-v)*du1dt\
                    -khi1[ibad[0],ibad[1]]*v*du2dt\
                    +khi2[ibad[0],ibad[1]]*v*du2dt\
                    +klo2[ibad[0],ibad[1]]*(1.0-v)*du1dt
            
            dkgooddT[ibad[0],ipoint,ibad[1]] = dxdt
            if return_dlnp and not p_clamped:
                dkgooddlnp[ibad[0],ipoint,ibad[1]] = (-klo1[ibad[0],ibad[1]]*(1.0-u1) - klo2[ibad[0],ibad[1]]*u1
                                                      + khi1[ibad[0],ibad[1]]*(1.0-u2) + khi2[ibad[0],ibad[1]]*u2) / (PRESS[ip+1]-PRESS[ip])
            

        if return_dlnp:
            return kgood,dkgooddT,dkgooddlnp
        return kgood,dkgooddT

    ######################################################################################################
    def calc_klbl(self,npoints,press,temp,MakePlot=False):
        """
        Calculate the absorption coefficient at a given pressure and temperature
        looking at pre-tabulated line-by-line tables (assumed to be already stored in this class)

        Input parameters
        -------------------
        @param npoints: int
            Number of p-T points at which to calculate the cross sections
        @param press: 1D array
            Pressure levels (atm)
        @param temp: 1D array
            Temperature levels (K)

        Optional parameters
        ---------------------
        @param wavemin: real
            Minimum wavenumber (cm-1) or wavelength (um)
        @param wavemax: real
            Maximum wavenumber (cm-1) or wavelength (um)


        Outputs
        ---------

        K(NWAVE,NPOINTS,NGAS) :: Absorption cross sections of each gas in each p-T point

        """

        #Interpolating to the correct pressure and temperature
        ########################################################

        #K (NWAVE,NP,NT,NGAS)
        PRESS = np.log(self.PRESS)
        TEMP = self.TEMP
        kgood = np.zeros((self.NWAVE, npoints, self.NGAS))
        for ipoint in range(npoints):

            p_l = np.log(press[ipoint])
            if p_l < np.min(PRESS):
                p_l = np.min(PRESS)
            if p_l > np.max(PRESS):
                p_l = np.max(PRESS)

            t_l = temp[ipoint]

            ip = np.searchsorted(PRESS, p_l) - 1
            if ip < 0:
                ip = 0
            if ip >= len(PRESS) - 1:
                ip = len(PRESS) - 2

            v = (p_l - PRESS[ip]) / (PRESS[ip + 1] - PRESS[ip])


            if self.NT < 0:
                Tn = TEMP[ip]
                Tn2 = TEMP[ip + 1]
            else:
                Tn = TEMP
                Tn2 = TEMP
            
            #Clamping the temperature to the range tabulated at each pressure level (as in get_klbl.f)
            t1 = min(max(t_l, Tn[0]), Tn[-1])
            t2 = min(max(t_l, Tn2[0]), Tn2[-1])
                
            it1 = np.searchsorted(Tn, t1) - 1
            if it1 < 0:
                it1 = 0
            if it1 >= len(Tn) - 1:
                it1 = len(Tn) - 2
            u1 = (t1 - Tn[it1]) / (Tn[it1 + 1] - Tn[it1])
                
                
            it2 = np.searchsorted(Tn2, t2) - 1
            if it2 < 0:
                it2 = 0
            if it2 >= len(Tn2) - 1:
                it2 = len(Tn2) - 2
            u2 = (t2 - Tn2[it2]) / (Tn2[it2 + 1] - Tn2[it2])

            
            klo1 = np.zeros((self.NWAVE, self.NGAS))
            klo2 = np.zeros((self.NWAVE, self.NGAS))
            khi1 = np.zeros((self.NWAVE, self.NGAS))
            khi2 = np.zeros((self.NWAVE, self.NGAS))

            if self.K is not None:
                # Look-up tables are stored in memory
                klo1[:, :] = self.K[:, ip, it1, :]
                klo2[:, :] = self.K[:, ip, it1 + 1, :]
                khi1[:, :] = self.K[:, ip + 1, it2, :]
                khi2[:, :] = self.K[:, ip + 1, it2 + 1, :]
            else:
                
                #In this case the look-up tables are not stored in memory and need to be read online    
                #It is assumed that in this case they are HDF5 tables            
                import h5py
                
                for igas in range(self.NGAS):
                    
                    with h5py.File(self.LOCATION[igas],'r') as f:
                        kfile = f['K']
                        wave = f['WAVE']
                        
                        #Creating new array to make sure it matches the resolution of self.WAVE
                        vmin = np.round(np.float64(wave[0]), decimals=7)
                        delv = np.round(np.float64(wave[1] - wave[0]), decimals=7)
                        nwave = len(wave)
                        vmax = delv*(nwave-1) + vmin
                        wave = np.linspace(vmin,vmax,nwave)
                        
                        #Calculating the wavelengths to read
                        iwl = np.searchsorted(np.array(wave), np.min(self.WAVE), side='right') - 1
                        if iwl < 0:
                            iwl = 0

                        iwh = np.searchsorted(np.array(wave), np.max(self.WAVE), side='left')
                        if iwh >= nwave:
                            iwh = nwave - 1
                        
                        klo1[:,igas] = kfile[iwl:iwh+1,ip,it1,0]
                        klo2[:,igas] = kfile[iwl:iwh+1,ip,it1+1,0]
                        khi1[:,igas] = kfile[iwl:iwh+1,ip+1,it2,0]
                        khi2[:,igas] = kfile[iwl:iwh+1,ip+1,it2+1,0]
                    
            
            
            # Interpolating to get the k-coefficients at desired p-T
            igood = np.where((klo1 > 0.0) & (klo2 > 0.0) & (khi1 > 0.0) & (khi2 > 0.0))

            kgood[igood[0], ipoint, igood[1]] = (
                (1.0 - v) * (1.0 - u1) * np.log(klo1[igood[0], igood[1]])
                + v * (1.0 - u2) * np.log(khi1[igood[0], igood[1]])
                + v * u2 * np.log(khi2[igood[0], igood[1]])
                + (1.0 - v) * u1 * np.log(klo2[igood[0], igood[1]])
            )

            kgood[igood[0], ipoint, igood[1]] = np.exp(kgood[igood[0], ipoint, igood[1]])

            ibad = np.where((klo1 <= 0.0) | (klo2 <= 0.0) | (khi1 <= 0.0) | (khi2 <= 0.0))   # Linear interpolation if any corner is zero

            kgood[ibad[0], ipoint, ibad[1]] = (
                (1.0 - v) * (1.0 - u1) * klo1[ibad[0], ibad[1]]
                + v * (1.0 - u2) * khi1[ibad[0], ibad[1]]
                + v * u2 * khi2[ibad[0], ibad[1]]
                + (1.0 - v) * u1 * klo2[ibad[0], ibad[1]]
            )
            
        return kgood

    ######################################################################################################
    def calc_klblg_online(
            self,
            npoints : int,
            press : np.ndarray,
            temp : np.ndarray,
            amb_frac : float | np.ndarray = 0.0, # [N_ambient_gasses] or [NGAS,N_ambient_gasses]
            wave : None | np.ndarray = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """s_min
        Calculate the absorption coefficient at a given pressure and temperature
        from the LineData class

        Input parameters
        -------------------
        @param npoints: int
            Number of p-T points at which to calculate the cross sections
        @param press: 1D array
            Pressure levels (atm)
        @param temp: 1D array
            Temperature levels (K)

        Optional parameters
        ---------------------
        @param wavemin: real
            Minimum wavenumber (cm-1) or wavelength (um)
        @param wavemax: real
            Maximum wavenumber (cm-1) or wavelength (um)
        @param self_frac: real
            Fraction of the line broadening that is due to self-broadening (as opposed to broadening by the ambient gas)
        @param add_pressure_shift: bool
            Whether to include pressure shift in the line positions (NEMESIS does not include it)


        Outputs
        ---------

        K(NWAVE,NPOINTS,NGAS) :: Absorption cross sections of each gas in each p-T point
        dKdT(NWAVE,NPOINTS,NGAS) :: Rate of change of the absorption cross section with temperature for each gas in each p-T point

        """

        if wave is None:
            wave = self.WAVE
            nwave = self.NWAVE
        else:
            wave = np.array(wave)
            nwave = len(wave)
        
        # Get `amb_frac` into the correct format
        if isinstance(amb_frac, (int, float)):
            amb_frac = np.ones((self.N_AMB_GASSES,), dtype=float) * amb_frac
        
        assert np.all(np.sum(amb_frac, axis=-1) >= 0), f"amb_frac must sum to between 0 and 1 for all gasses {np.sum(amb_frac, axis=0)=}"
        assert np.all(np.sum(amb_frac, axis=-1) <= 1), f"amb_frac must sum to between 0 and 1 for all gasses {np.sum(amb_frac, axis=0)=}"

        #Calculating the line-by-line cross sections for each gas and each p-T point
        k = np.zeros((nwave, npoints, self.NGAS))
        dkdt = np.zeros((nwave, npoints, self.NGAS))
        k1 = np.empty((k.shape[0],), dtype=float)
        store = np.empty((4, max(x.max_lines_or_bins for x in self.LINE_DATA)), dtype=float)
        for igas in range(self.NGAS):

            _lgr.info(f'Gas {self.ID[igas]}, Isotope {self.ISO[igas]} - Calculating line-by-line cross sections at runtime...')
            
            #store = np.empty((4, self.LINE_DATA[igas].max_lines_or_bins), dtype=float)
            k1.fill(0.0)
            
            line_data_params = self.LINE_DATA_PARAMS[igas]
            lineshape_fn = SpectroscopicLineProfileEnum_to_lineshape_fn(line_data_params.lineshape) # lineshape function to use
            
            for ipoint in range(npoints):

                p_l = press[ipoint]
                t_l = temp[ipoint]
                
                self.LINE_DATA[igas].add_monochromatic_absorption(
                    wave_grid=wave,             # wavenumbers or wavelengths
                    t_calc=t_l,               # kelvin
                    p_calc=p_l,              # Atmospheres
                    wave_unit=self.ISPACE,  # unit of `waves` argument
                    lineshape_fn=lineshape_fn, # lineshape function to use
                    amb_frac = amb_frac[igas] if amb_frac.ndim == 2 else amb_frac,
                    
                    isotopic_abundance = line_data_params.isotopic_abundance,
                    s_floor = line_data_params.s_floor,
                    wn_calc_window = line_data_params.wn_calc_window,
                    wn_approx_window = line_data_params.wn_approx_window,
                    
                    include_lines = line_data_params.include_lines,
                    include_continuum = line_data_params.include_continuum,
                    include_pressure_shift=line_data_params.include_pressure_shift, # whether to include pressure shift in the line positions
                    use_cache = line_data_params.use_cache,
                    
                    store = store,
                    out = k[:,ipoint,igas],
                )

                self.LINE_DATA[igas].add_monochromatic_absorption(
                    wave_grid=wave,             # wavenumbers or wavelengths
                    t_calc=t_l+5.0,               # kelvin
                    p_calc=p_l,              # Atmospheres
                    lineshape_fn=lineshape_fn, # lineshape function to use
                    wave_unit=self.ISPACE,  # unit of `waves` argument
                    amb_frac = amb_frac[igas] if amb_frac.ndim == 2 else amb_frac,
                    
                    isotopic_abundance = line_data_params.isotopic_abundance,
                    s_floor = line_data_params.s_floor,
                    wn_calc_window = line_data_params.wn_calc_window,
                    wn_approx_window = line_data_params.wn_approx_window,
                    
                    include_lines = line_data_params.include_lines,
                    include_continuum = line_data_params.include_continuum,
                    include_pressure_shift=line_data_params.include_pressure_shift, # whether to include pressure shift in the line positions
                    use_cache = line_data_params.use_cache,
                    
                    out = k1,
                    store = store,
                )

                dkdt[:,ipoint,igas] = (k1-k[:,ipoint,igas])/5.0

        return k, dkdt

    ######################################################################################################
    def calc_klbl_online(
            self,
            npoints : int,
            press : np.ndarray,
            temp : np.ndarray,
            amb_frac : float | np.ndarray = 0.0, # [N_ambient_gasses] or [NGAS,N_ambient_gasses]
            wave : None | np.ndarray = None,
    ) -> np.ndarray:
        """
        Calculate the absorption coefficient at a given pressure and temperature
        from the LineData class

        Input parameters
        -------------------
        @param npoints: int
            Number of p-T points at which to calculate the cross sections
        @param press: 1D array
            Pressure levels (atm)
        @param temp: 1D array
            Temperature levels (K)

        Optional parameters
        ---------------------
        @param wavemin: real
            Minimum wavenumber (cm-1) or wavelength (um)
        @param wavemax: real
            Maximum wavenumber (cm-1) or wavelength (um)
        @param amb_frac: real
            Fraction of the line broadening that is due to self-broadening (as opposed to broadening by the ambient gas)

        Outputs
        ---------

        K(NWAVE,NPOINTS,NGAS) :: Absorption cross sections of each gas in each p-T point

        """
        
        _lgr.debug(f'{npoints=}')
        _lgr.debug(f'{press=}')
        _lgr.debug(f'{temp=}')
        _lgr.debug(f'{amb_frac=}')
        _lgr.debug(f'{wave=}')
        
        _lgr.debug(f'{self.ID=}')
        _lgr.debug(f'{self.ISO=}')
        _lgr.debug(f'{len(self.LINE_DATA)=}')
        _lgr.debug(f'{self.NGAS=}')

        #Defining the wavelengths at which to calculate the cross sections
        if wave is None:
            wave = self.WAVE
            nwave = self.NWAVE
        else:
            wave = np.array(wave)
            nwave = len(wave)
        
        # Get `amb_frac` into the correct format
        if isinstance(amb_frac, (int, float)):
            amb_frac = np.ones((self.N_AMB_GASSES,), dtype=float) * amb_frac
        
        assert np.all(np.sum(amb_frac, axis=-1) >= 0), f"amb_frac must sum to between 0 and 1 for all gasses {np.sum(amb_frac, axis=0)=}"
        assert np.all(np.sum(amb_frac, axis=-1) <= 1), f"amb_frac must sum to between 0 and 1 for all gasses {np.sum(amb_frac, axis=0)=}"
            
        #Calculating the line-by-line cross sections for each gas and each p-T point
        k = np.zeros((nwave, npoints, self.NGAS))
        for igas in range(self.NGAS):
            
            _lgr.debug(f'{self.LINE_DATA[igas]=}')
            _lgr.info(f'Gas {self.ID[igas]}, Isotope {self.ISO[igas]} - Calculating line-by-line cross sections at runtime...')

            line_data_params = self.LINE_DATA_PARAMS[igas]
            lineshape_fn = SpectroscopicLineProfileEnum_to_lineshape_fn(line_data_params.lineshape)

            for ipoint in range(npoints):
                p_l = press[ipoint]
                t_l = temp[ipoint]

                k[:,ipoint,igas]= self.LINE_DATA[igas].calculate_monochromatic_absorption(
                    wave_grid=wave,            # wavenumbers or wavelengths
                    t_calc=t_l,                # kelvin
                    p_calc=p_l,                # Atmospheres
                    wave_unit=self.ISPACE,     # unit of `waves` argument
                    lineshape_fn=lineshape_fn, # lineshape function to use
                    amb_frac = amb_frac[igas] if amb_frac.ndim == 2 else amb_frac,
                    
                    isotopic_abundance = line_data_params.isotopic_abundance,
                    s_floor = line_data_params.s_floor,
                    wn_calc_window = line_data_params.wn_calc_window,
                    wn_approx_window = line_data_params.wn_approx_window,
                    
                    include_lines = line_data_params.include_lines,
                    include_continuum = line_data_params.include_continuum,
                    include_pressure_shift=line_data_params.include_pressure_shift, # whether to include pressure shift in the line positions
                    #use_cache = line_data_params.use_cache,
                    use_cache = False,
                )

        return k


    ######################################################################################################
    def _ktable_pt_coeffs(self,press1,temp1):
        """
        Indices and weights to interpolate the k-tables to pressure press1 (atm) and temperature temp1 (K),
        as in get_k.f / get_kg.f: log(p) and T are clamped to the table range (T per pressure level
        if the temperatures depend on pressure, NT<0).

        Returns ip, v, dvdlnp, (it1,u1,dudt1), (it2,u2,dudt2), where 1 refers to pressure level ip and 2 to ip+1,
        and dvdlnp and dudt are the rates of change of v with ln(press1) and of u with temp1 (zero where clamped)
        """
        PRESS = np.log(self.PRESS)
        p_l = min(max(np.log(press1),PRESS.min()),PRESS.max())
        ip = int(np.clip(np.searchsorted(PRESS,p_l)-1,0,len(PRESS)-2))
        v = (p_l-PRESS[ip])/(PRESS[ip+1]-PRESS[ip])
        #Rate of change of v with ln(press1) (zero where the pressure is clamped)
        dvdlnp = 1.0/(PRESS[ip+1]-PRESS[ip]) if p_l == np.log(press1) else 0.0

        if self.NT<0:
            TEMPS = (self.TEMP[ip],self.TEMP[ip+1])
        else:
            TEMPS = (self.TEMP,self.TEMP)

        coeffs = []
        for Tn in TEMPS:
            t1 = min(max(temp1,Tn[0]),Tn[-1])
            it = int(np.clip(np.searchsorted(Tn,t1)-1,0,len(Tn)-2))
            dudt = 1./(Tn[it+1]-Tn[it]) if t1==temp1 else 0.0   #No dependence on temperature where it is clamped
            coeffs.append( (it, (t1-Tn[it])/(Tn[it+1]-Tn[it]), dudt) )

        return ip,v,dvdlnp,coeffs[0],coeffs[1]

    ######################################################################################################

    def _ktable_interp_pt(self,press1,temp1,linear=False,return_dlnp=False):
        """
        Interpolate the k-tables (self.K) to pressure press1 (atm) and temperature temp1 (K), as in
        get_k.f / get_kg.f: the interpolation is linear in log(k) unless any of the four table corners
        is <= 0 at the first g-ordinate, in which case it is linear in k for all g-ordinates.

        Returns k(NWAVE,NG,NGAS) and dk/dT(NWAVE,NG,NGAS), and dk/dln(press1)(NWAVE,NG,NGAS) if return_dlnp
        """
        ip,v,dvdlnp,(it1,u1,dudt1),(it2,u2,dudt2) = self._ktable_pt_coeffs(press1,temp1)

        y1 = self.K[:,:,ip,it1,:]
        y4 = self.K[:,:,ip,it1+1,:]
        y2 = self.K[:,:,ip+1,it2,:]
        y3 = self.K[:,:,ip+1,it2+1,:]

        if linear:
            klog = np.zeros((self.K.shape[0],1,self.K.shape[4]),dtype=bool)
        else:
            klog = ((y1[:,0,:]>0.0) & (y2[:,0,:]>0.0) & (y3[:,0,:]>0.0) & (y4[:,0,:]>0.0))[:,None,:]

        Y1,Y2,Y3,Y4 = [np.where(klog,np.log(np.maximum(y,1.0e-37)),y) for y in (y1,y2,y3,y4)]

        x = (1.0-v)*((1.0-u1)*Y1 + u1*Y4) + v*((1.0-u2)*Y2 + u2*Y3)
        dxdt = (1.0-v)*(Y4-Y1)*dudt1 + v*(Y3-Y2)*dudt2

        k = np.where(klog,np.exp(np.where(klog,x,0.0)),x)
        dkdt = np.where(klog,k*dxdt,dxdt)

        if return_dlnp:
            #Rate of change with ln(pressure)
            dxdlnp = (((1.0-u2)*Y2 + u2*Y3) - ((1.0-u1)*Y1 + u1*Y4)) * dvdlnp
            return k,dkdt,np.where(klog,k*dxdlnp,dxdlnp)
        return k,dkdt

    ######################################################################################################

    def calc_kg(self,npoints,press,temp,WAVECALC=None,MakePlot=False,return_dlnp=False):
        """
        Calculate the k-coefficients at a given pressure and temperature
        looking at pre-tabulated k-tables (assumed to be already stored in this class)

        Input parameters
        -------------------
        @param npoints: int
            Number of p-T points at which to calculate the cross sections
        @param press: 1D array
            Pressure levels (atm)
        @param temp: 1D array
            Temperature levels (K)

        Optional parameters
        ---------------------
        @param wavemin: real
            Minimum wavenumber (cm-1) or wavelength (um)
        @param wavemax: real
            Maximum wavenumber (cm-1) or wavelength (um)
        @param return_dlnp: bool
            If True, the rate of change of the k-coefficients with ln(pressure) is also returned (not implemented
            with WAVECALC)

        Outputs
        ---------

        k(NWAVE,NG,NPOINTS,NGAS) :: k-coefficients of each gas in each p-T point
        dkdT(NWAVE,NG,NPOINTS,NGAS) :: Rate of change of the k-coefficients with temperature
        dkdlnP(NWAVE,NG,NPOINTS,NGAS) :: Rate of change of the k-coefficients with ln(pressure) (only if return_dlnp)
        """
        if return_dlnp and WAVECALC is not None:
            raise NotImplementedError('calc_kg :: return_dlnp is not implemented with WAVECALC')

        #Interpolating the k-coefficients to the correct pressure and temperature
        #############################################################################

        #K (NWAVE,NG,NPOINTS,NGAS)

        kgood = np.zeros([self.NWAVE,self.NG,npoints,self.NGAS])
        dkgooddT = np.zeros([self.NWAVE,self.NG,npoints,self.NGAS])
        dkgooddlnp = np.zeros([self.NWAVE,self.NG,npoints,self.NGAS]) if return_dlnp else None
        for ipoint in range(npoints):
            if return_dlnp:
                kgood[:,:,ipoint,:],dkgooddT[:,:,ipoint,:],dkgooddlnp[:,:,ipoint,:] = self._ktable_interp_pt(press[ipoint],temp[ipoint],return_dlnp=True)
            else:
                kgood[:,:,ipoint,:],dkgooddT[:,:,ipoint,:] = self._ktable_interp_pt(press[ipoint],temp[ipoint])

        #Checking that the calculation wavenumbers coincide with the wavenumbers in the k-tables
        ##########################################################################################

        if WAVECALC is not None:

            NWAVEC = len(WAVECALC)
            kret = np.zeros([NWAVEC,self.NG,npoints,self.NGAS])
            dkretdT = np.zeros([NWAVEC,self.NG,npoints,self.NGAS])

            #Checking if k-tables are defined in irregularly spaced wavenumber grid
            delv = 0.0
            Irr = 0
            for iv in range(self.NWAVE-1):
                delv1 = self.WAVE[iv+1] - self.WAVE[iv]
                if iv==0:
                    delv = delv1
                    pass

                if abs((delv1-delv)/(delv))>0.001:
                    Irr = 1
                    break
                else:
                    delv = delv1
                    continue

            #If they are defined in a regular grid, we interpolate to the nearest value
            if Irr==0:
                for i in range(npoints):
                    for j in range(self.NGAS):
                        for k in range(self.NG):
                            f = scipy.interpolate.interp1d(self.WAVE,kgood[:,k,i,j])
                            kret[:,k,i,j] = f(WAVECALC)
                            f = scipy.interpolate.interp1d(self.WAVE,dkgooddT[:,k,i,j])
                            dkretdT[:,k,i,j] = f(WAVECALC)
            else:
                for i in range(NWAVEC):
                    iv = np.argmin(np.abs(self.WAVE-WAVECALC[i]))
                    kret[i,:,:,:] = kgood[iv,:,:,:]
                    dkretdT[i,:,:,:] = dkgooddT[iv,:,:,:]

        else:
            kret = kgood
            dkretdT = dkgooddT
        if return_dlnp:
            return kret,dkretdT,dkgooddlnp
        return kret,dkretdT

    ######################################################################################################
    def calc_k(self,npoints,press,temp,WAVECALC=None,MakePlot=False,linear=False):
        """
        Calculate the k-coefficients at a given pressure and temperature
        looking at pre-tabulated k-tables (assumed to be already stored in this class)

        Input parameters
        -------------------
        @param npoints: int
            Number of p-T points at which to calculate the cross sections
        @param press: 1D array
            Pressure levels (atm)
        @param temp: 1D array
            Temperature levels (K)

        Optional parameters
        ---------------------
        @param WAVECALC: 1D array
            Wavenumbers or wavelengths at which to calculate the k-coefficients
        @param linear: bool
            If True, the interpolation is done linearly. If False, it is done in log-space
        """

        #Interpolating the k-coefficients to the correct pressure and temperature
        #############################################################################

        #K (NWAVE,NG,NPOINTS,NGAS)
        kgood = np.zeros([self.NWAVE,self.NG,npoints,self.NGAS])
        for ipoint in range(npoints):
            kgood[:,:,ipoint,:] = self._ktable_interp_pt(press[ipoint],temp[ipoint],linear=linear)[0]

        #Checking that the calculation wavenumbers coincide with the wavenumbers in the k-tables
        ##########################################################################################
        
        if WAVECALC is not None:
            NWAVEC = len(WAVECALC)
            kret = np.zeros([NWAVEC,self.NG,npoints,self.NGAS])
            # Precompute indices and weights for WAVECALC
            precomputed_indices = np.zeros((NWAVEC,2),dtype=int)
            precomputed_weights = np.zeros(NWAVEC)

            for iwave in range(NWAVEC):
                wave = WAVECALC[iwave]
                iw_closest = np.searchsorted(self.WAVE, wave)  # Find insertion point

                iw_low = max(iw_closest - 1, 0)
                iw_high = min(iw_closest, len(self.WAVE) - 1)
                if iw_high == iw_low:
                    iw_high = min(iw_high + 1, len(self.WAVE) - 1)

                wave_low = self.WAVE[iw_low]
                wave_high = self.WAVE[iw_high]
                w = (wave - wave_low) / (wave_high - wave_low) if wave_high != wave_low else 0

                precomputed_indices[iwave] = ((iw_low, iw_high))
                precomputed_weights[iwave] = (w)

            kret = interpolate_k_values(npoints, self.NGAS, NWAVEC, precomputed_indices,
                                             precomputed_weights, kgood, self.DELG, kret)
        else:
            kret = kgood
        
        return kret


###############################################################################################

"""
Created on Tue Jul 22 17:27:12 2021

@author: juanalday

Other functions interacting with the Spectroscopy class
"""


def read_ltahead(filename):
    """
    Read the header information in a line-by-line look-up table
    written with the standard format of Nemesis

    @param filename: str
        Name of the .lta file
    """

    #Opening file
    if not filename.endswith('.lta'):
        filename += '.lta'
    
    with open(archnemesis_resolve_path(filename), 'rb') as f:
        
        _ = int(np.fromfile(f,dtype='int32',count=1)[0]) # irec0
        nwave = np.fromfile(f,dtype='int32',count=1)[0]
        vmin = np.fromfile(f,dtype='float32',count=1)[0]
        delv = np.fromfile(f,dtype='float32',count=1)[0]
        npress = int(np.fromfile(f,dtype='int32',count=1)[0])
        ntemp = int(np.fromfile(f,dtype='int32',count=1)[0])
        gasID = int(np.fromfile(f,dtype='int32',count=1)[0])
        isoID = int(np.fromfile(f,dtype='int32',count=1)[0])
        
        # Convert explicitly rounding to 7 decimals (float32 precision)
        vmin = np.round(np.float64(vmin), decimals=7)
        delv = np.round(np.float64(delv), decimals=7)

        presslevels = np.fromfile(f,dtype='float32',count=npress)
        if ntemp > 0:
            templevels = np.fromfile(f,dtype='float32',count=ntemp)
        else:
            templevels = np.zeros((npress,2))
            for i in range(npress):
                templevels[i] = np.fromfile(f,dtype='float32',count=-ntemp)

    return nwave,vmin,delv,npress,ntemp,gasID,isoID,presslevels,templevels


###############################################################################################

def read_ktahead(filename):

    """
        FUNCTION NAME : read_ktahead_nemesis()

        DESCRIPTION : Read the header information in a correlated-k look-up table written with the standard format of Nemesis

        INPUTS :

            filename :: Name of the file (supposed to have a .kta extension)

        OPTIONAL INPUTS: none

        OUTPUTS :

            nwave :: Number of wavelength points
            wave :: Wavelength (um) / Wavenumber (cm-1) array
            npress :: Number of pressure levels
            ntemp :: Number of temperature levels
            gasID :: RADTRAN gas ID
            isoID :: RADTRAN isotopologue ID
            pressleves(np) :: Pressure levels (atm)
            templeves(np) :: Temperature levels (K)

        CALLING SEQUENCE:

            nwave,wave,fwhm,npress,ntemp,ng,gasID,isoID,g_ord,del_g,presslevels,templevels = read_ktahead(filename)

        MODIFICATION HISTORY : Juan Alday (29/04/2019)

    """
    #Opening file
    if not filename.endswith('.kta'):
        filename += '.kta'
    
    with open(archnemesis_resolve_path(filename), 'rb') as f:

        _ = int(np.fromfile(f,dtype='int32',count=1)[0]) # irec0
        nwave = int(np.fromfile(f,dtype='int32',count=1)[0])
        vmin = np.fromfile(f,dtype='float32',count=1)[0]
        delv = np.fromfile(f,dtype='float32',count=1)[0]
        fwhm = np.fromfile(f,dtype='float32',count=1)[0]
        npress = int(np.fromfile(f,dtype='int32',count=1)[0])
        ntemp = int(np.fromfile(f,dtype='int32',count=1)[0])
        ng = int(np.fromfile(f,dtype='int32',count=1)[0])
        gasID = int(np.fromfile(f,dtype='int32',count=1)[0])
        isoID = int(np.fromfile(f,dtype='int32',count=1)[0])

        # Convert explicitly rounding to 7 decimals (float32 precision)
        vmin = np.round(np.float64(vmin), decimals=7)
        delv = np.round(np.float64(delv), decimals=7)

        g_ord = np.fromfile(f,dtype='float32',count=ng)
        del_g = np.fromfile(f,dtype='float32',count=ng)

        _ = np.fromfile(f,dtype='float32',count=1)
        _ = np.fromfile(f,dtype='float32',count=1)

        presslevels = np.fromfile(f,dtype='float32',count=npress)

        N1 = abs(ntemp)
        if ntemp < 0:
            templevels = np.zeros([npress,N1])
            for i in range(npress):
                for j in range(N1):
                    templevels[i,j] =  np.fromfile(f,dtype='float32',count=1)
        else:
            templevels = np.fromfile(f,dtype='float32',count=ntemp)

        #Reading central wavelengths in non-uniform grid
        if delv>0.0:
            vmax = delv*(nwave-1) + vmin
            wavetot = np.linspace(vmin,vmax,nwave)
        else:
            wavetot = np.zeros(nwave)
            wavetot[:] = np.fromfile(f,dtype='float32',count=nwave)

    return nwave,wavetot,fwhm,npress,ntemp,ng,gasID,isoID,g_ord,del_g,presslevels,templevels


def read_header_lta_hdf5(filename):
    """
        FUNCTION NAME : read_header_lta_hdf5()

        DESCRIPTION : Read the header of the look-up line-by-line tables stored in HDF5 files

        INPUTS :

            filename :: Name of the look-up table file

        OPTIONAL INPUTS: none

        OUTPUTS :

            ilbl :: Look-up table type (0 - correlated-k ; 2 - line-by-line)
            wave :: Wavelength (um) / Wavenumber (cm-1) array
            npress :: Number of pressure levels
            ntemp :: Number of temperature levels
            gasID :: RADTRAN gas ID
            isoID :: RADTRAN isotopologue ID
            pressleves(np) :: Pressure levels (atm)
            templeves(np) :: Temperature levels (K)
            
        CALLING SEQUENCE:

            ilbl,wave,npress,ntemp,gasID,isoID,presslevels,templevels = read_header_lta_hdf5(filename)

        MODIFICATION HISTORY : Juan Alday (29/04/2023)
    """
    
    import h5py
    
    #Opening file
    filename = filename if filename.endswith('.h5') else (filename+'.h5')

    with h5py.File(filename,'r') as f:

        ilbl = h5py_helper.retrieve_data(f, 'ILBL', np.int32)
        if ilbl==SpectralCalculationModeEnum.LINE_BY_LINE_TABLES:
            wave = h5py_helper.retrieve_data(f, 'WAVE', np.array)
            npress = h5py_helper.retrieve_data(f, 'NP', np.int32)
            ntemp = h5py_helper.retrieve_data(f, 'NT', np.int32)
            gasID = h5py_helper.retrieve_data(f, 'ID', np.int32)
            isoID = h5py_helper.retrieve_data(f, 'ISO', np.int32)
            presslevels = h5py_helper.retrieve_data(f, 'PRESS', np.array)
            templevels = h5py_helper.retrieve_data(f, 'TEMP', np.array)
        else:
            raise ValueError('error in read_header_lta_hdf5 :: the defined ilbl in the look-up table must be 2')
        

    return ilbl,wave,npress,ntemp,gasID,isoID,presslevels,templevels


###############################################################################################
def read_lbltable(filename,wavemin,wavemax):

    """
        FUNCTION NAME : read_lbltable()

        DESCRIPTION : Read the line-by-line look-up table written with the standard format of Nemesis

        INPUTS :

            filename :: Name of the file (supposed to have a .lta extension)
            wavemin :: Minimum wavenumber to read (cm-1)
            wavemax :: Maximum wavenumber to read (cm-1)

        OPTIONAL INPUTS: none

        OUTPUTS :

            npress :: Number of pressure levels
            ntemp :: Number of temperature levels
            gasID :: RADTRAN gas ID
            isoID :: RADTRAN isotopologue ID
            presslevels(np) :: Pressure levels (atm)
            templevels(np) :: Temperature levels (K)
            nwave :: Number of wavenumbers
            wave :: Wavenumber array (cm-1)
            k(nwave,np,nt) :: Absorption coefficient at each p-T point (cm2)

        CALLING SEQUENCE:

            npress,ntemp,gasID,isoID,presslevels,templevels,nwave,wave,k = read_lbltable(filename,wavemin,wavemax)

        MODIFICATION HISTORY : Juan Alday (25/09/2019)

    """
    #Opening file
    if not filename.endswith('.lta'):
        filename += '.lta'
    
    _lgr.debug(f'{filename=}')
    with open(archnemesis_resolve_path(filename), 'rb') as f:

        #nbytes_int32 = 4
        nbytes_float32 = 4

        #Reading header
        irec0 = np.fromfile(f,dtype='int32',count=1)[0]
        _lgr.debug(f'{irec0=}')
        nwavelta = np.fromfile(f,dtype='int32',count=1)[0]
        _lgr.debug(f'{nwavelta=}')
        vmin = np.fromfile(f,dtype='float32',count=1)[0]
        _lgr.debug(f'{vmin=}')
        delv = np.fromfile(f,dtype='float32',count=1)[0]
        _lgr.debug(f'{delv=}')
        npress = np.fromfile(f,dtype='int32',count=1)[0]
        _lgr.debug(f'{npress=}')
        ntemp = np.fromfile(f,dtype='int32',count=1)[0]
        _lgr.debug(f'{ntemp=}')
        gasID = np.fromfile(f,dtype='int32',count=1)[0]
        _lgr.debug(f'{gasID=}')
        isoID = np.fromfile(f,dtype='int32',count=1)[0]
        _lgr.debug(f'{isoID=}')

        # Convert explicitly rounding to 7 decimals (float32 precision)
        vmin = np.round(np.float64(vmin), decimals=7)
        delv = np.round(np.float64(delv), decimals=7)

        presslevels = np.fromfile(f,dtype='float32',count=npress)
        
        if ntemp > 0:
            templevels = np.fromfile(f,dtype='float32',count=ntemp)
        else:
            templevels = np.zeros((npress,2))
            for i in range(npress):
                templevels[i] = np.fromfile(f,dtype='float32',count=-ntemp)

        #Calculating the wavenumbers to be read
        vmax = vmin + delv * (nwavelta-1)
        wavelta = np.linspace(vmin,vmax,nwavelta)

        wn_idxs = np.nonzero( (wavemin<=wavelta) & (wavelta<=wavemax) )[0]
        _lgr.debug(f'{wn_idxs=}')
        
        nwave = len(wn_idxs)
        wave = np.zeros(nwave)
        wave[:] = wavelta[wn_idxs]

        #Reading the absorption coefficients
        #######################################
        k = np.zeros([nwave,npress,abs(ntemp)], dtype=np.float64)

        #Jumping until we get to the minimum wavenumber
        njump = npress*abs(ntemp)*(wn_idxs[0])
        ioff = njump*nbytes_float32 + (irec0-1)*nbytes_float32
        f.seek(ioff,0)

        #Reading the coefficients we require
        k_out = np.fromfile(f,dtype='float32',count=abs(ntemp)*npress*nwave)
        il = 0
        for ik in range(nwave):
            for i in range(npress):
                k[ik,i,:] = (k_out[il:il+abs(ntemp)] / BINARY_K_ABS_PACK_INTO_FLOAT_FACTOR)
                il = il + abs(ntemp)
    
    return npress,ntemp,gasID,isoID,presslevels,templevels,nwave,wave,k


###############################################################################################
def read_ktable(filename,wavemin,wavemax):

    """
        FUNCTION NAME : read_ktable()

        DESCRIPTION : Read the correlated-k look-up table written with the standard format of Nemesis

        INPUTS :

            filename :: Name of the file (supposed to have a .kta extension)
            wavemin :: Minimum wavenumber to read (cm-1)
            wavemax :: Maximum wavenumber to read (cm-1)

        OPTIONAL INPUTS: none

        OUTPUTS :

            gasID :: Nemesis gas identifier
            isoID :: Nemesis isotopologue identifier
            nwave :: Number of wavenumbers
            wave(nwave) :: Wavenumbers or wavelengths
            fwhm :: Full width at half maximum
            ng :: Number of g-ordinates
            g_ord(ng) :: g-ordinates
            del_g(ng) :: Intervals of g-ordinates
            npress :: Number of pressure levels
            presslevels(npress) :: Pressure levels (atm)
            ntemp :: Number of temperature levels
            templevels(ntemp) :: Temperature levels (K)
            k_g(nwave,ng,npress,ntemp) :: K coefficients

        CALLING SEQUENCE:

            gasID,isoID,nwave,wave,fwhm,ng,g_ord,del_g,npress,presslevels,ntemp,templevels,k_g = read_ktable(filename,wavemin,wavemax)

        MODIFICATION HISTORY : Juan Alday (05/03/2021)

    """
    #Opening file
    if not filename.endswith('.kta'):
        filename += '.kta'
    
    with open(archnemesis_resolve_path(filename), 'rb') as f:

        nbytes_int32 = 4
        nbytes_float32 = 4
        ioff = 0

        #Reading header
        irec0 = int(np.fromfile(f,dtype='int32',count=1)[0])
        nwavekta = int(np.fromfile(f,dtype='int32',count=1)[0])
        vmin = np.fromfile(f,dtype='float32',count=1)[0]
        delv = np.fromfile(f,dtype='float32',count=1)[0]
        fwhm = float(np.fromfile(f,dtype='float32',count=1)[0])
        npress = int(np.fromfile(f,dtype='int32',count=1)[0])
        ntemp = int(np.fromfile(f,dtype='int32',count=1)[0])
        ng = int(np.fromfile(f,dtype='int32',count=1)[0])
        gasID = int(np.fromfile(f,dtype='int32',count=1)[0])
        isoID = int(np.fromfile(f,dtype='int32',count=1)[0])

        # Convert explicitly rounding to 7 decimals (float32 precision)
        vmin = np.round(np.float64(vmin), decimals=7)
        delv = np.round(np.float64(delv), decimals=7)

        ioff = ioff + 10 * nbytes_int32

        g_ord = np.zeros(ng)
        del_g = np.zeros(ng)
        N1 = abs(ntemp)   #ntemp<0: temperatures depend on pressure, templevels(npress,N1)
        presslevels = np.zeros(npress)
        g_ord[:] = np.fromfile(f,dtype='float32',count=ng)
        del_g[:] = np.fromfile(f,dtype='float32',count=ng)

        ioff = ioff + 2*ng*nbytes_float32

        _ = np.fromfile(f,dtype='float32',count=1)[0]
        _ = np.fromfile(f,dtype='float32',count=1)[0]

        ioff = ioff + 2*nbytes_float32

        presslevels[:] = np.fromfile(f,dtype='float32',count=npress)
        if ntemp<0:
            templevels = np.fromfile(f,dtype='float32',count=npress*N1).reshape(npress,N1).astype('float64')
        else:
            templevels = np.fromfile(f,dtype='float32',count=ntemp)

        ioff = ioff + npress*nbytes_float32+templevels.size*nbytes_float32

        #Reading central wavelengths in non-uniform grid
        if delv>0.0:
            vmax = delv*(nwavekta-1) + vmin
            wavetot = np.linspace(vmin,vmax,nwavekta)
        else:
            wavetot = np.zeros([nwavekta])
            wavetot[:] = np.fromfile(f,dtype='float32',count=nwavekta)
            ioff = ioff + nwavekta*nbytes_float32

        #Calculating the wavenumbers to be read
        ins = np.where( (wavetot>=wavemin) & (wavetot<=wavemax) )[0]
        nwave = len(ins)
        wave = np.zeros([nwave])
        wave[:] = wavetot[ins]

        #Reading the k-coefficients
        #######################################

        k_g = np.zeros([nwave,ng,npress,N1], dtype=np.float64)

        #Jumping until we get to the minimum wavenumber
        njump = npress*N1*ng*ins[0]
        ioff = njump*nbytes_float32 + (irec0-1)*nbytes_float32
        f.seek(ioff,0)

        #Reading the coefficients we require
        k_out = np.fromfile(f,dtype='float32',count=N1*npress*ng*nwave)
        il = 0
        for ik in range(nwave):
            for i in range(npress):
                for j in range(N1):
                    k_g[ik,:,i,j] = (k_out[il:il+ng] / BINARY_K_ABS_PACK_INTO_FLOAT_FACTOR)
                    il = il + ng

    return gasID,isoID,nwave,wave,fwhm,ng,g_ord,del_g,npress,presslevels,ntemp,templevels,k_g

######################################################################################################

def write_lbltable(filename,npress,ntemp,gasID,isoID,presslevels,templevels,nwave,vmin,delv,k,DOUBLE=False):

    """
        FUNCTION NAME : write_lbltable()

        DESCRIPTION : Read a .lta file (binary file) with the information about the absorption cross-section
                      of a given gas at different pressure and temperature levels

        INPUTS :

            filename :: Name of the file (supposed to have a .kta extension)

        OPTIONAL INPUTS:

            DOUBLE :: If True, the parameters are written with double precision (double) rather than single (float)

        OUTPUTS :

            npress :: Number of pressure levels
            ntemp :: Number of temperature levels
            gasID :: NEMESIS gas ID (see manual)
            isoID :: NEMESIS isotopologue ID (0 for all isotopes)
            presslevels(npress) :: Pressure levels (atm)
            templevels(ntemp) :: Temperature levels (K)
            nwave :: Number of spectral points in lbl-table
            vmin :: Minimum wavelength/wavenumber (um/cm-1)
            delv :: Wavelength/wavenumber step (um/cm-1)
            k(nwave,npress,ntemp) :: Absorption cross-section (cm2)

        CALLING SEQUENCE:

            write_lbltable(filename,npress,ntemp,gasID,isoID,presslevels,templevels,nwave,vmin,delv,k)

        MODIFICATION HISTORY : Juan Alday (06/08/2021)

    """

    import struct

    #Opening file
    if not filename.endswith('.lta'):
        filename += '.lta'
    
    if np.any(presslevels < 0):
        raise ValueError("error in write_lbltable :: Pressure levels must be non-negative")

    with open(archnemesis_resolve_path(filename), 'wb') as f:

        irec0 = 9 + npress + ntemp    #Don't know why this 9 is like this, but it works for a Linux/Ubuntu machine
        bin=struct.pack('i',irec0) #IREC0
        f.write(bin)

        bin=struct.pack('i',nwave) #NWAVE
        f.write(bin)

        if DOUBLE==True:
            df = 'd'
        else:
            df = 'f'

        bin=struct.pack(df,vmin) #VMIN
        f.write(bin)

        bin=struct.pack(df,delv) #DELV
        f.write(bin)

        bin=struct.pack('i',npress) #NPRESS
        f.write(bin)

        bin=struct.pack('i',ntemp) #NTEMP
        f.write(bin)

        bin=struct.pack('i',gasID) #GASID
        f.write(bin)

        bin=struct.pack('i',isoID) #ISOID
        f.write(bin)

        myfmt=df*len(presslevels)
        bin=struct.pack(myfmt,*presslevels) #PRESSLEVELS
        f.write(bin)

        myfmt=df*len(templevels)
        bin=struct.pack(myfmt,*templevels) #TEMPLEVELS
        f.write(bin)

        for i in range(nwave):
            for j in range(npress):
                tmp = k[i,j,:] * BINARY_K_ABS_PACK_INTO_FLOAT_FACTOR
                
                # Use NumPy's tobytes instead of struct.pack
                if DOUBLE:
                    f.write(tmp.astype(np.float64).tobytes())
                else:
                    f.write(tmp.astype(np.float32).tobytes())

    
###############################################################################################
def write_ktable(filename,gasID,isoID,g_ord,del_g,presslevels,templevels,nwave,vmin,delv,fwhm,k_g,wave=None):
    """
    FUNCTION NAME : write_ktable()

    DESCRIPTION : Write a correlated-k look-up table in standard Nemesis .kta format

    INPUTS :

        filename :: Name of the output file ('.kta' appended if missing)
        gasID :: Nemesis gas identifier
        isoID :: Nemesis isotopologue identifier
        g_ord(ng) :: g-ordinates
        del_g(ng) :: g-intervals
        presslevels(npress) :: Pressure levels (atm)
        templevels(ntemp) or (npress,ntemp) :: Temperature levels (K); if 2D, the temperatures
                                                depend on pressure and NT=-ntemp is written
        nwave :: Number of spectral points
        vmin :: Minimum wavenumber/wavelength
        delv :: Increment in wavenumber/wavelength
        fwhm :: Full width at half maximum of instrument lineshape
        k_g(nwave,ng,npress,ntemp) :: K coefficients

    """

    if not filename.endswith('.kta'):
        filename += '.kta'

    # Dimensions
    ng = g_ord.size
    npress = presslevels.size
    templevels = np.asarray(templevels)
    ntemp = templevels.shape[-1]
    ntemp_header = -ntemp if templevels.ndim==2 else ntemp

    # -------------------------
    # Compute IREC0 (in float32 words)
    # -------------------------
    irec0 = (10 + 2*ng + 3 + npress + templevels.size)

    if delv <= 0.0:
        irec0 += nwave

    with open(archnemesis_resolve_path(filename), 'wb') as f:

        # Header
        np.int32(irec0).tofile(f)
        np.int32(nwave).tofile(f)
        np.float32(vmin).tofile(f)
        np.float32(delv).tofile(f)
        np.float32(fwhm).tofile(f)
        np.int32(npress).tofile(f)
        np.int32(ntemp_header).tofile(f)
        np.int32(ng).tofile(f)
        np.int32(gasID).tofile(f)
        np.int32(isoID).tofile(f)

        # g-ordinates
        np.asarray(g_ord, dtype='float32').tofile(f)
        np.asarray(del_g, dtype='float32').tofile(f)

        # Dummy padding (Nemesis legacy)
        np.float32(0.0).tofile(f)
        np.float32(0.0).tofile(f)

        # Pressure & temperature
        np.asarray(presslevels, dtype='float32').tofile(f)
        np.asarray(templevels, dtype='float32').tofile(f)

        # Non-uniform spectral grid
        if delv <= 0.0:
            np.asarray(wave, dtype='float32').tofile(f)

        # -------------------------
        # k-coefficients
        # Order MUST match read_ktable():
        # wave -> press -> temp -> g
        # -------------------------
        for iw in range(nwave):
            for ip in range(npress):
                for it in range(ntemp):
                    np.asarray(
                        k_g[iw, :, ip, it] * BINARY_K_ABS_PACK_INTO_FLOAT_FACTOR,
                        dtype='float32'
                    ).tofile(f)


######################################################################################################
    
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

            ig = ig +1
            if ig < ng:
                sum1 = (1.0-frac)*weight[iloop]
                k_g[ig] = (1.0-frac)*cont_weight[iloop]

    if ig == ng-1:
        k_g[ig] = k_g[ig]/sum1

    return k_g

######################################################################################################

@njit
def interpolate_k_values(npoints, NGAS, NWAVEC, precomputed_indices, precomputed_weights, kgood, del_g, kret):
    for ipoint in range(npoints):
        for igas in range(NGAS):
            for iwave in range(NWAVEC):
                iw_low, iw_high = precomputed_indices[iwave]
                w = precomputed_weights[iwave]

                # Interpolate k-values across pressure, temperature, and wavenumber
                k_interpolated_1 = kgood[iw_low, :, ipoint, igas]
                k_interpolated_2 = kgood[iw_high, :, ipoint, igas]

                k_interp = np.concatenate((k_interpolated_1, k_interpolated_2))
                weight = np.concatenate((del_g * (1 - w), del_g * w))

                if 0 < w < 1:
                    kret[iwave, :, ipoint, igas] = rank(weight, k_interp, del_g)
                elif w == 0:
                    kret[iwave, :, ipoint, igas] = k_interpolated_1
                else:  # w == 1
                    kret[iwave, :, ipoint, igas] = k_interpolated_2

    return kret

######################################################################################################

def calc_lbltable(outname,                       #Name of the output .lta file
                  gasID,isoID,                   #Gas information
                  npress,p0,pn,                  #Pressure grid
                  ntemp,t0,tn,                   #Temperature grid
                  ispace,nwave,wavemin,delwave,  #Wavenumber grid
                  iproc,                         #Lineshape identifier
                  wn_calc_window,                #Wavenumber calculation window (cm-1)
                  wn_approx_window,              #Wavenumber window at which an approximation for the wings is applied (cm-1)
                  self_frac,                     #Self-broadening fraction
                  line_database,                 #Database
                  pf_database=default_pf_base,   #Partition function database (default = TIPS2025)
                  cont_database=None,            #Pseudo-continuum database (If not None, it will use the same as the line_database)
                  include_pressure_shift=True,   #Flag to include pressure shift in the waveumbers
                  n_chunks=1,                    #Number of chunks to split the wavenumber grid into for the calculations (default = 1, i.e. no splitting)
                  n_cores=1,                     #Number of cores to use in the calculations (if >1, parallel processes are used. maximum value is n_chunks) 
                  write_hdf5=False,              #If True, write the output in HDF5 format (default = False, i.e. write in binary .lta format)
):
    """
    Calculate a line-by-line look-up table for a given gas
    at specified pressure and temperature levels

    Input parameters
    -----------------
    @param gasID: int
        Nemesis gas identifier
    @param isoID: int
        Nemesis isotopologue identifier
    @param npress: int
        Number of pressure levels
    @param p0: float
        Minimum pressure level (atm)
    @param pn: float
        Maximum pressure level (atm)
    @param ntemp: int
        Number of temperature levels
    @param t0: float
        Minimum temperature level (K)
    @param tn: float
        Maximum temperature level (K)
    @param ispace: int
        Spectral unit (0 - wavenumbers (cm-1); 1 - wavelength (um))
    @param nwave: int
        Number of wavenumber/wavelength points
    @param wavemin: float
        Minimum wavenumber/wavelength (cm-1/um)
    @param delwave: float
        Wavenumber/wavelength step (cm-1/um)
    @param iproc: int
        Lineshape identifier (see possible cases in SpectroscopicLineProfileEnum)
    @param wn_calc_window: float
        Wavenumber window for lineshape calculation (cm-1)
    @param wn_calc_window: float
        Wavenumber window for lineshape wing approximation (cm-1)
    @param self_frac: float
        Self-broadening fraction (0 - complete self-broadening, 1 - complete air broadening)
    @param line_database: str
        Path to archnemesis spectroscopic database to use ('HITRAN','GEISA', etc.)
    @param pf_database: str
        Path to archnemesis partition function database (default = TIPS2025)
    @param cont_database: str
        Path to archnemesis pseudo-continuum database (default = None). If None, it is assumed
        it is the same as the line_database
    @param include_pressure_shift: bool
        If True, include pressure shift in the waveumber of the lines
    @param n_chunks: int
        Number of chunks to split the wavenumber grid into for the calculations (default = 1, i.e. no splitting)
    @param n_cores: int
        Number of cores to use in the calculations (if >1, parallel processes are used. maximum value is n_chunks)
    @param write_hdf5: bool
        If True, write the output in HDF5 format (default = False, i.e. write in binary .lta format)
    """

    from joblib import Parallel, delayed


    #Initialising spectroscopy class
    Spectroscopy  = ans.Spectroscopy_0(ILBL=1)
    Spectroscopy.NGAS = 0
    Spectroscopy.ISPACE = ispace

    #Calculating spectral points
    wavemax = wavemin + delwave * (nwave - 1)
    waves = np.linspace( wavemin , wavemax , nwave )

    #Defining line data parameters
    line_data_params = ans.MolLineDataParams(
        lineshape=iproc,
        wn_calc_window=wn_calc_window,
        wn_approx_window=wn_approx_window,
        include_pressure_shift=include_pressure_shift,
        s_min=1.0e-50,
        s_floor=0.0,
        amb_gas=[ans.enum.AmbientGasEnum.AIR],
    )

    #Editing class
    Spectroscopy.add_line_by_line_runtime(
            mol_id=gasID,
            iso_id=isoID,
            waves=waves,
            fpath_ld=line_database, 
            fpath_pf=pf_database,
            fpath_pc=cont_database,
            wave_unit=ispace,
            mol_line_data_params=line_data_params,
    )

    #Calculating the pressure grid
    ############################################################################

    presslevels = np.linspace( np.log(p0) , np.log(pn), npress )
    Spectroscopy.NP = npress
    Spectroscopy.PRESS = np.exp(presslevels)

    #Calculating the temperature grid
    ############################################################################

    templevels = np.linspace( t0 , tn, ntemp )
    Spectroscopy.NT = ntemp
    Spectroscopy.TEMP = templevels

    Spectroscopy.assess()

    #Fetching line data
    Spectroscopy.read_tables(wavemin, wavemax)

    #Dividing the spectral grid into chunks for the calculations
    ############################################################################

    nwave_chunk = int(nwave / n_chunks)
    if nwave_chunk < 1:
        nwave_chunk = 1
        n_chunks = nwave
    chunks = np.array_split(np.arange(len(Spectroscopy.WAVE)), n_chunks)

    #Starting calculations
    ############################################################################

    #Looping through the pressure and temperature levels to calculate the absorption cross sections
    k = np.zeros((Spectroscopy.NWAVE, Spectroscopy.NP, Spectroscopy.NT, Spectroscopy.NGAS))

    if n_cores > n_chunks:
        _lgr.warning(f"n_cores ({n_cores}) is greater than n_chunks ({n_chunks}). Setting n_cores = n_chunks.")
        n_cores = n_chunks

    if n_cores == 1:
        
        for ichunk in range(n_chunks):
            k[chunks[ichunk],:,:,:] = calc_lbltable_chunk(chunks[ichunk],copy.deepcopy(Spectroscopy),self_frac)
    
    elif n_cores > 1:

        # Calculate each wavelength chunk in parallel
        results = Parallel(n_jobs=n_cores, prefer="threads")(
            delayed(calc_lbltable_chunk)(
                chunks[ichunk],
                copy.deepcopy(Spectroscopy),
                self_frac
            )
            for ichunk in range(n_chunks)
        )

        # Assemble the final array
        for ichunk, result in enumerate(results):
            k[chunks[ichunk], :, :, :] = result

    else:
        raise ValueError("n_cores must be a positive integer")

    Spectroscopy.K = k[:,:,:,np.newaxis]

    #Writing the look-up table
    ############################################################################

    if write_hdf5:
        Spectroscopy.ILBL = SpectralCalculationModeEnum.LINE_BY_LINE_TABLES
        Spectroscopy.write_table_hdf5(gasID,isoID,outname)
    else:
        write_lbltable(outname,npress,ntemp,gasID,isoID,Spectroscopy.PRESS,Spectroscopy.TEMP,nwave,wavemin,delwave,k,DOUBLE=False)


######################################################################################################

def calc_lbltable_chunk(iwaves,Spectroscopy,self_frac): 

    Spectroscopy.NWAVE = len(iwaves)
    Spectroscopy.WAVE = Spectroscopy.WAVE[iwaves]

    if Spectroscopy.ISPACE == 0:
        unit = 'cm-1'
    else:
        unit = 'um'

    _lgr.info(f'Calculating absorption cross-sections for wavenumber range {Spectroscopy.WAVE[0]:.2f} - {Spectroscopy.WAVE[-1]:.2f} {unit}')

    k = np.zeros((Spectroscopy.NWAVE, Spectroscopy.NP, Spectroscopy.NT, Spectroscopy.NGAS))
    for i in range(Spectroscopy.NP):
        _lgr.info(f'({i+1}/{Spectroscopy.NP}) Pressure level {Spectroscopy.PRESS[i]:.2e} atm')
        pressx = np.ones(Spectroscopy.NT) * Spectroscopy.PRESS[i]
        k[:,i,:,0] = Spectroscopy.calc_klbl_online(
            Spectroscopy.NT,
            pressx,
            Spectroscopy.TEMP,
            amb_frac=1.-self_frac)[:,:,0]

    return k

############################################################################################################################################

def calc_ktable(outname,                       #Name of the output .Kta file
                gasID,isoID,                   #Gas information
                npress,p0,pn,                  #Pressure grid
                ntemp,t0,tn,                   #Temperature grid
                ispace,nwave,wavemin,delwave,  #Wavenumber grid
                ng,                            #Number of g-ordinates
                iproc,                         #Lineshape identifier
                wn_calc_window,                #Wavenumber calculation window (cm-1)
                wn_approx_window,              #Wavenumber window at which an approximation for the wings is applied (cm-1)
                self_frac,                     #Self-broadening fraction
                line_database,                 #Database
                pf_database=default_pf_base,   #Partition function database (default = TIPS2025)
                cont_database=None,            #Pseudo-continuum database (If not None, it will use the same as the line_database)
                Measurement=None,              #Measurement class to read the ILS (NFIL,VFIL,AFIL parameters) 
                include_pressure_shift=True,   #Flag to include pressure shift in the waveumbers
                n_cores=1,                     #Number of cores to use in the calculations (if >1, parallel processes are used)
                n_chunks=1,                    #Number of chunks to split the wavenumber grid into for the calculations
):
    """
    Calculate a correlated-k look-up table for a given gas
    at specified pressure and temperature levels

    Input parameters
    -----------------
    @param gasID: int
        Nemesis gas identifier
    @param isoID: int
        Nemesis isotopologue identifier
    @param npress: int
        Number of pressure levels
    @param p0: float
        Minimum pressure level (atm)
    @param pn: float
        Maximum pressure level (atm)
    @param ntemp: int
        Number of temperature levels
    @param t0: float
        Minimum temperature level (K)
    @param tn: float
        Maximum temperature level (K)
    @param ispace: int
        Spectral unit (0 - wavenumbers (cm-1); 1 - wavelength (um))
    @param nwave: int
        Number of wavenumber/wavelength points
    @param wavemin: float
        Minimum wavenumber/wavelength (cm-1/um)
    @param delwave: float
        Wavenumber/wavelength step (cm-1/um)
    @param iproc: int
        Lineshape identifier (see possible cases in SpectroscopicLineProfileEnum)
    @param ng: int
        Number of g-ordinates
    @param wn_calc_window: float
        Wavenumber window for lineshape calculation (cm-1)
    @param wn_approx_window: float
        Wavenumber window for lineshape wing approximation (cm-1)
    @param self_frac: float
        Self-broadening fraction (0 - complete self-broadening, 1 - complete air broadening)
    @param line_database: str
        Path to archnemesis spectroscopic database to use ('HITRAN','GEISA', etc.)
    @param pf_database: str
        Path to archnemesis partition function database (default = TIPS2025)
    @param cont_database: str
        Path to archnemesis pseudo-continuum database (default = None). If None, it is assumed
        it is the same as the line_database
    @param Measurement: Measurement class
        Measurement class to read the instrument lineshape (NFIL,VFIL,AFIL parameters) (default = None)
        If None, it is assumed that the bins are square bins (i.e., constant weighting across the bin width).
    @param include_pressure_shift: bool
        If True, include pressure shift in the waveumber of the lines
    @param n_chunks: int
        Number of chunks to split the wavenumber grid into for the calculations
    @param n_cores: int
        Number of cores to use in the calculations (if >1, parallel processes are used. maximum value is n_chunks)
    """

    from joblib import Parallel, delayed
    import copy

    #Initialising spectroscopy class for storing k-coefficients
    ############################################################################

    Spectroscopy  = ans.Spectroscopy_0(ILBL=0)
    Spectroscopy.NGAS = 1
    Spectroscopy.ISPACE = ispace
    Spectroscopy.ID = [gasID]
    Spectroscopy.ISO = [isoID]
    Spectroscopy.LOCATION = [outname]

    #Calculating the pressure grid
    presslevels = np.linspace( np.log(p0) , np.log(pn), npress )
    Spectroscopy.NP = npress
    Spectroscopy.PRESS = np.exp(presslevels)

    #Calculating the temperature grid
    templevels = np.linspace( t0 , tn, ntemp )
    Spectroscopy.NT = ntemp
    Spectroscopy.TEMP = templevels

    #Calculating the spectral grid
    wavemax = wavemin + delwave * (nwave - 1)
    wave = np.linspace( wavemin , wavemax , nwave )
    Spectroscopy.NWAVE = nwave
    Spectroscopy.WAVE = wave

    # Gauss–Legendre points and weights for g-ordinates
    Spectroscopy.NG = ng
    x, w = np.polynomial.legendre.leggauss(ng)
    Spectroscopy.G_ORD = 0.5 * (x + 1.0)
    Spectroscopy.DELG = 0.5 * w

    Spectroscopy.assess()


    #Initialising spectroscopy class for calculating the absorption coefficients
    ############################################################################

    #Initialising spectroscopy class
    Spectroscopy_LBL  = ans.Spectroscopy_0(ILBL=1)
    Spectroscopy_LBL.NGAS = 0
    Spectroscopy_LBL.ISPACE = ispace

    #Calculating spectral points (although this will be re-defined for each bin)
    wavemax = wavemin + delwave * (nwave - 1)
    waves = np.linspace( wavemin , wavemax , nwave )

    #Defining line data parameters
    line_data_params = ans.MolLineDataParams(
        lineshape=iproc,
        wn_calc_window=wn_calc_window,
        wn_approx_window=wn_approx_window,
        include_pressure_shift=include_pressure_shift,
        s_min=1.0e-50,
        s_floor=0.0,
        amb_gas=[ans.enum.AmbientGasEnum.AIR],
    )

    #Editing class
    Spectroscopy_LBL.add_line_by_line_runtime(
            mol_id=gasID,
            iso_id=isoID,
            waves=waves,
            fpath_ld=line_database, 
            fpath_pf=pf_database,
            fpath_pc=cont_database,
            wave_unit=ispace,
            mol_line_data_params=line_data_params,
    )

    #Calculating the pressure grid
    presslevels = np.linspace( np.log(p0) , np.log(pn), npress )
    Spectroscopy_LBL.NP = npress
    Spectroscopy_LBL.PRESS = np.exp(presslevels)

    #Calculating the temperature grid
    templevels = np.linspace( t0 , tn, ntemp )
    Spectroscopy_LBL.NT = ntemp
    Spectroscopy_LBL.TEMP = templevels

    Spectroscopy_LBL.assess()

    #Dividing the spectral grid into chunks for the calculations
    ############################################################################

    nwave_chunk = int(nwave / n_chunks)
    if nwave_chunk < 1:
        nwave_chunk = 1
        n_chunks = nwave
    
    chunks = np.array_split(np.arange(len(Spectroscopy.WAVE)), n_chunks)

    #Starting calculations
    ############################################################################

    #Looping through the pressure and temperature levels to calculate the k-coefficients
    k_coefficients = np.zeros((Spectroscopy.NWAVE, Spectroscopy.NG, Spectroscopy.NP, Spectroscopy.NT))

    if n_cores > n_chunks:
        _lgr.warning(f"n_cores ({n_cores}) is greater than n_chunks ({n_chunks}). Setting n_cores = n_chunks.")
        n_cores = n_chunks

    if n_cores == 1:
        
        for ichunk in range(n_chunks):
            k_coefficients[chunks[ichunk],:,:,:] = calc_ktable_chunk(chunks[ichunk],Spectroscopy,Spectroscopy_LBL,self_frac,Measurement)
    
    elif n_cores > 1:

        # Calculate each wavelength chunk in parallel
        results = Parallel(n_jobs=n_cores, prefer="threads")(
            delayed(calc_ktable_chunk)(
                chunks[ichunk],
                Spectroscopy,
                copy.deepcopy(Spectroscopy_LBL),
                self_frac,
                Measurement,
            )
            for ichunk in range(n_chunks)
        )

        # Assemble the final array
        for ichunk, result in enumerate(results):
            k_coefficients[chunks[ichunk], :, :, :] = result

    else:
        raise ValueError("n_cores must be a positive integer")

    Spectroscopy.K = k_coefficients[:,:,:,:,np.newaxis]

    if Measurement is not None:
        fwhm = Measurement.FWHM
    else:
        fwhm = 0.0

    #Writing the look-up table
    write_ktable(outname,gasID,isoID,Spectroscopy.G_ORD,Spectroscopy.DELG,Spectroscopy.PRESS,Spectroscopy.TEMP,Spectroscopy.NWAVE,Spectroscopy.WAVE.min(),delwave,fwhm,k_coefficients)

#######################################################################################################################################################################################################

def calc_ktable_chunk(iwaves,Spectroscopy,Spectroscopy_LBL,self_frac,Measurement):

    iwavemin = iwaves[0]
    iwavemax = iwaves[-1]
    nwave = len(iwaves)

    #Calculating the required spectral range for the line-by-line calculations in the bin. If a Measurement class is provided, the spectral range is defined by the convolution of the instrument lineshape with the bin width. If not, the spectral range is defined as the bin width (delwave).
    if Measurement is not None:
        vchunkmin = Spectroscopy.WAVE[iwavemin] - (Measurement.VFIL[0:Measurement.NFIL[iwavemin],iwavemin]-Measurement.VCONV[iwavemin,0]).max()
        vchunkmax = Spectroscopy.WAVE[iwavemax] + (Measurement.VFIL[0:Measurement.NFIL[iwavemax],iwavemax]-Measurement.VCONV[iwavemax,0]).max()
    else:
        delwave = Spectroscopy.WAVE[1] - Spectroscopy.WAVE[0]
        vchunkmin = Spectroscopy.WAVE[iwavemin] - delwave / 2.
        vchunkmax = Spectroscopy.WAVE[iwavemax] + delwave / 2.

    vchunkmean = np.mean(Spectroscopy.WAVE[iwaves])

    #Downloading the line data for the required spectral range
    _lgr.info(f'Selecting lines in the spectral range {vchunkmin:.2f} - {vchunkmax:.2f} for the calculations')

    linedata = Spectroscopy_LBL.LINE_DATA[0]
    lineparams = Spectroscopy_LBL.LINE_DATA_PARAMS[0]
    ispace = Spectroscopy_LBL.ISPACE

    if ispace == WaveUnitEnum.Wavelength_um:
        wnchunkmin = 1. / vchunkmax * 1.0e4
        wnchunkmax = 1. / vchunkmin * 1.0e4
    else:
        wnchunkmin = vchunkmin
        wnchunkmax = vchunkmax

    linedata.set_params(
        vmin = wnchunkmin - lineparams.wn_approx_window * 2., 
        vmax = wnchunkmax + lineparams.wn_approx_window * 2., 
        wave_unit = 0,
    ).fetch_linedata()

    # Download partition function tables for the gas isotopes
    linedata.fetch_partition_fn()

    #Checking that there are lines in the spectral range. If not, the k-coefficients will be set to zero and a warning will be issued.
    k_coefficients = np.zeros((nwave,Spectroscopy.NG, Spectroscopy.NP, Spectroscopy.NT))
    if len(linedata.combined_line_data.NU) == 0:
        return k_coefficients

    #Calculating the k-coefficients for the given bin
    for ip in range(Spectroscopy.NP):

        for it in range(Spectroscopy.NT):

            pressx = Spectroscopy.PRESS[ip]
            tempx = Spectroscopy.TEMP[it]

            #Estimating the spacing in the cross section calculations
            alpha_d = linedata.calculate_doppler_width(tempx, combined_output=True)
            gamma_l = linedata.calculate_lorentz_width(tempx,pressx, amb_frac=1.-self_frac, combined_output=True)
            hwhm_voigt = 0.5346 * gamma_l + np.sqrt( 0.2166 * gamma_l**2. + alpha_d **2. )

            delwn_calc = np.min(hwhm_voigt) / 5.
            if ispace == WaveUnitEnum.Wavelength_um:
                delv_calc = delwn_calc * (vchunkmean**2.) / 1.0e4
            else:
                delv_calc = delwn_calc

            ncalc = int((vchunkmax-vchunkmin)/delv_calc)
            wavecalc = np.linspace(vchunkmin,vchunkmax,ncalc)  

            _lgr.info(f'Calculating k-coefficients at p = {pressx} atm and t = {tempx} K. Number of spectral points in lbl calculations = {ncalc} with a resolution of {delv_calc}')

            #Calculating the absorption coefficients at the line-by-line level for the given pressure and temperature
            Spectroscopy_LBL.NWAVE = ncalc
            Spectroscopy_LBL.WAVE = wavecalc

            kabs = Spectroscopy_LBL.calc_klbl_online(1,[pressx],[tempx],amb_frac=1.-self_frac)[:,0,0]

            iwavex = 0
            for iwave in iwaves:

                #Calculating the required spectral range for the line-by-line calculations in the bin. 
                #If a Measurement class is provided, the spectral range is defined by the convolution of the instrument lineshape with the bin width. If not, the spectral range is defined as the bin width (delwave).
                if Measurement is not None:
                    vbinmin = Spectroscopy.WAVE[iwave] - (Measurement.VFIL[0:Measurement.NFIL[iwave],iwave]-Measurement.VCONV[iwave,0]).max()
                    vbinmax = Spectroscopy.WAVE[iwave] + (Measurement.VFIL[0:Measurement.NFIL[iwave],iwave]-Measurement.VCONV[iwave,0]).max()
                else:
                    delwave = Spectroscopy.WAVE[1] - Spectroscopy.WAVE[0]
                    vbinmin = Spectroscopy.WAVE[iwave] - delwave / 2.
                    vbinmax = Spectroscopy.WAVE[iwave] + delwave / 2.

                #Sorting the absorption coefficients in the bin
                mask = (wavecalc >= vbinmin) & (wavecalc <= vbinmax)
                idx = np.argsort(kabs[mask])
                wavesel = wavecalc[mask]
                k_sorted = kabs[mask][idx]

                #Considering the instrument lineshape if needed
                if Measurement is not None:
                    delta_wave = wavesel[idx] - Spectroscopy.WAVE[iwave]
                    ils_sorted = np.interp(delta_wave,Measurement.VFIL[0:Measurement.NFIL[iwave],iwave]-Measurement.VCONV[iwave,0],Measurement.AFIL[0:Measurement.NFIL[iwave],iwave])
                else:
                    ils_sorted = np.ones_like(wavesel)

                #Calculating the cumulative distribution function of the absorption coefficients in the bin
                delvarray = np.zeros_like(k_sorted) + (wavecalc[1]-wavecalc[0])
                g_sorted = np.cumsum(ils_sorted * delvarray) / np.sum(ils_sorted * delvarray)

                #Interpolate to get the k-coefficients at the g-ordinates
                k_coefficients[iwavex,:,ip,it] = np.interp(Spectroscopy.G_ORD, g_sorted, k_sorted)
                iwavex += 1

    return k_coefficients

######################################################################################################

def convert_lbltable_to_ktable(Spectroscopy_LBL, Measurement, ng=20):
    """
    Convert a line-by-line look-up table to a correlated-k look-up table using the provided Measurement class.

    Input parameters
    -----------------
    @param Spectroscopy_LBL: class
        Line-by-line spectroscopy class
    @param Measurement: class
        Measurement class to read the instrument lineshape (VCONV,NFIL,VFIL,AFIL parameters)
    @param ng: int
        Number of g-ordinates
    """

    # Create a new Spectroscopy class for the correlated-k table
    Spectroscopy_K = ans.Spectroscopy_0(ILBL=0)
    Spectroscopy_K.NGAS = Spectroscopy_LBL.NGAS
    Spectroscopy_K.ISPACE = Spectroscopy_LBL.ISPACE
    Spectroscopy_K.ID = Spectroscopy_LBL.ID
    Spectroscopy_K.ISO = Spectroscopy_LBL.ISO
    Spectroscopy_K.LOCATION = Spectroscopy_LBL.LOCATION

    # Copy pressure and temperature levels
    Spectroscopy_K.NP = Spectroscopy_LBL.NP
    Spectroscopy_K.PRESS = Spectroscopy_LBL.PRESS.copy()
    Spectroscopy_K.NT = Spectroscopy_LBL.NT
    Spectroscopy_K.TEMP = Spectroscopy_LBL.TEMP.copy()

    if Measurement.NGEOM > 1:
        raise ValueError("Measurement class with NGEOM > 1 is not supported for correlated-k conversion.")

    # Copy wavenumber/wavelength grid
    Spectroscopy_K.NWAVE = Measurement.NCONV[0]
    Spectroscopy_K.WAVE = Measurement.VCONV[:Spectroscopy_K.NWAVE,0].copy()

    # Setting up the spectral resolution
    if Measurement.FWHM > 0.0:
        Spectroscopy_K.FWHM = Measurement.FWHM
    else:
        Spectroscopy_K.FWHM = 0.0

    # Set g-ordinates and weights for the correlated-k table
    x, w = np.polynomial.legendre.leggauss(ng)
    Spectroscopy_K.NG = ng
    Spectroscopy_K.G_ORD = 0.5 * (x + 1.0)
    Spectroscopy_K.DELG = 0.5 * w

    # Initialize k-coefficients array
    k_coefficients = np.zeros((Spectroscopy_K.NWAVE, ng, Spectroscopy_K.NP, Spectroscopy_K.NT, Spectroscopy_K.NGAS))

    # Loop over each spectral point to convert to correlated-k
    for iwave in range(Spectroscopy_K.NWAVE):

        #Calculating the size of each bin
        if Spectroscopy_K.FWHM == 0.0:
            delwave = Spectroscopy_K.WAVE[1] - Spectroscopy_K.WAVE[0]
            vbinmin = Spectroscopy_K.WAVE[iwave] - delwave / 2.
            vbinmax = Spectroscopy_K.WAVE[iwave] + delwave / 2.
        else:
            vbinmin = Measurement.VFIL[0:Measurement.NFIL[iwave],iwave].min()
            vbinmax = Measurement.VFIL[0:Measurement.NFIL[iwave],iwave].max()

        for igas in range(Spectroscopy_K.NGAS):
            for ip in range(Spectroscopy_K.NP):
                for it in range(Spectroscopy_K.NT):

                    #Selecting the absorption coefficients in the bin
                    mask = (Spectroscopy_LBL.WAVE >= vbinmin) & (Spectroscopy_LBL.WAVE <= vbinmax)
                    kabs = Spectroscopy_LBL.K[mask,ip,it,igas]
                    idx = np.argsort(kabs)
                    wavesel = Spectroscopy_LBL.WAVE[mask]
                    k_sorted = kabs[idx]

                    #Considering the instrument lineshape if needed
                    if Measurement.FWHM != 0.0:
                        delta_wave = wavesel[idx] - Spectroscopy_K.WAVE[iwave]
                        ils_sorted = np.interp(delta_wave,Measurement.VFIL[0:Measurement.NFIL[iwave],iwave]-Measurement.VCONV[iwave,0],Measurement.AFIL[0:Measurement.NFIL[iwave],iwave])
                    else:
                        ils_sorted = np.ones_like(wavesel)

                    #Calculating the cumulative distribution function of the absorption coefficients in the bin
                    delvarray = np.zeros_like(k_sorted) + (Spectroscopy_LBL.WAVE[1]-Spectroscopy_LBL.WAVE[0])
                    g_sorted = np.cumsum(ils_sorted * delvarray) / np.sum(ils_sorted * delvarray)

                    #Interpolate to get the k-coefficients at the g-ordinates
                    k_coefficients[iwave,:,ip,it,igas] = np.interp(Spectroscopy_K.G_ORD, g_sorted, k_sorted)

    Spectroscopy_K.edit_K(k_coefficients)
    Spectroscopy_K.assess()

    return Spectroscopy_K