#!/usr/local/bin/python3
# -*- coding: utf-8 -*-
#
# archNEMESIS - Python implementation of the NEMESIS radiative transfer and retrieval code
# OptimalEstimation_0.py - Object to represent the optimal estimation retrieval properties.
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

from __future__ import annotations  #  for 3.9 compatability

#import sys
from typing import NamedTuple, Self, Iterable
from copy import deepcopy
import textwrap

import numpy as np
import matplotlib.pyplot as plt

from archnemesis import Variables_0, ForwardModel_0
from archnemesis.enum import WaveUnitEnum, SpectraUnitEnum
from archnemesis.helpers.maths_helper import is_diagonal
import archnemesis.helpers.h5py_helper as h5py_helper

from ._DumpStrMixin import DumpStrMixin

import archnemesis.cfg.logs as logging
_lgr = logging.getLogger(__name__)
_lgr.setLevel(logging.INFO)
progress_lgr = logging.getLogger(__name__, progress=True)
progress_lgr.setLevel(logging.INFO)

#!/usr/local/bin/python3
# -*- coding: utf-8 -*-

###############################################################################################

"""
Created on Tue Mar 29 17:27:12 2021

@author: juanalday

Optimal Estimation Class. It includes all parameters that are relevant for the retrieval of parameters using
                          the Optimal Estimation formalism
"""

class IterationData(NamedTuple):
    NX : int
    NY : int
    NITER : int
    ITER : int
    CHISQ : float
    PHI : float
    XN : np.ndarray  # [NX]
    XA : np.ndarray  # [NX]
    Y : np.ndarray   # [NY]
    SE : np.ndarray  # [NY]
    YN_PREV : np.ndarray # [NY]
    YN : np.ndarray  # [NY]
    KK : np.ndarray  # [NY,NX]

    @classmethod
    def read_itr(cls, runname) -> Iterable[Self]:
        """
            Read "runname.itr" file"
            
            fitr.write(f'{OptimalEstimation.NX}    {OptimalEstimation.NY}    {OptimalEstimation.NITER}    {it}\n')
            fitr.write(f'{OptimalEstimation.CHISQ:09.4E}    {OptimalEstimation.PHI:09.4E}\n')
            fitr.write('    '.join(f'{xn1:09.4E}' for xn1 in XN1) + '\n')
            fitr.write('    '.join(f'{xa:09.4E}' for xa in OptimalEstimation.XA) + '\n')
            fitr.write('    '.join(f'{y:09.4E}' for y in OptimalEstimation.Y) + '\n')
            fitr.write('    '.join(f'{se:09.4E}' for se in np.diag(OptimalEstimation.SE)) + '\n')
            fitr.write('    '.join(f'{yn1:09.4E}' for yn1 in YN1) + '\n')
            fitr.write('    '.join(f'{yn:09.4E}' for yn in OptimalEstimation.YN) + '\n')
            for i in range(OptimalEstimation.NX):
                fitr.write('    '.join(f'{kk:09.4E}' for kk in OptimalEstimation.KK[:,i]) + '\n')
            fitr.write('\n')
        """
        with open(runname+'.itr', 'r') as f:
            # Only empty when at EOF (an empty line returns "\n")
            i=0
            fortran_format : bool = False
            
            aline = f.readline()
            # Read any empty lines or lines that are comments (start with '#')
            while aline.strip(' \t') == '\n' or aline.strip(' \t').startswith('#'):
                aline = f.readline()
            
            while len(aline) > 0:
                # FORTRAN NEMESIS has 3 entries on first line, and CHISQ is the full value (not reduced)
                # ARCHENEMSIS has 4 entires, and CHISQ is the reduced chisq value
                #print(f'AAA: {aline=}')
                #print(f'AAA: {len(aline)=}')
                val_tpl = tuple(map(int, aline.strip().split()))
                #print(f'{aline=}')
                if len(val_tpl) == 4:
                    nx, ny, niter, iter = val_tpl
                    fortran_format = False
                elif len(val_tpl) == 3:
                    nx, ny, niter = val_tpl
                    iter = i
                    fortran_format = True
                else:
                    raise RuntimeError('The first entry for each section of a <runname>.itr file must have 3 (FORTRAN nemesis) or 4 (archnemesis) entries.')
                
                val_tpl = tuple(map(float, (aline := f.readline()).strip().split()))
                #print(f'{aline=}')
                if fortran_format:
                    chisq = val_tpl[0] / ny # set to reduced CHISQ as archnemesis expects
                    phi = val_tpl[1]
                else:
                    chisq, phi = val_tpl
                
                xn = np.array(tuple(map(float, (aline := f.readline()).strip().split())))
                #print(f'{aline=}')
                xa = np.array(tuple(map(float, (aline := f.readline()).strip().split())))
                y = np.array(tuple(map(float, (aline := f.readline()).strip().split())))
                se = np.array(tuple(map(float, (aline := f.readline()).strip().split())))
                yn_prev = np.array(tuple(map(float, (aline := f.readline()).strip().split())))
                yn = np.array(tuple(map(float, (aline := f.readline()).strip().split())))
                kk = np.array([tuple(map(float, (aline := f.readline()).strip().split())) for _ in range(nx)])
                #print(f'{kk.shape=}')
                
                yield IterationData(nx,ny,niter,iter,chisq,phi,xn,xa,y,se,yn_prev,yn,kk)
                
                i += 1
                #print(f'{aline=}')
                #print('SHOULD BE AFTER ALL DATA')
                aline = f.readline() # read the next line
                #print(f'{aline=}')
                # Read any empty lines or lines that are comments (start with '#')
                while aline.strip(' \t') == '\n' or aline.strip(' \t').startswith('#'):
                    aline = f.readline()
                    #print(f'{aline=}')
                #print(f'XXX: {aline=}')
                #print(f'XXX: {len(aline)=}')
                #print('ITERATE LOOP')
            
        #print('RETURN')
        return

class OptimalEstimation_0(DumpStrMixin):

    @classmethod
    def from_itr(cls, runname):
        """
        Read "runname.itr" file, populate OptimalEstimation object as if it was the output of "coreretOE(...)"
        
        
        """
        _lgr.info(f'Creating {cls.__name__} instance from {runname}.itr file')
        
        last_iteration = tuple(x for x in IterationData.read_itr(runname))[-1]
        
        instance = cls(
            IRET=0, 
            NITER=last_iteration.NITER, 
            NX=last_iteration.NX, 
            NY=last_iteration.NY, 
            PHILIMIT=None, # We don't have this information so ignore it
            NCORES=None # we don't have this information so ignore it
        )
        
        instance.CHISQ = last_iteration.CHISQ
        instance.PHI = last_iteration.PHI
        instance.edit_XN(last_iteration.XN)
        instance.edit_XA(last_iteration.XA)
        instance.edit_Y(last_iteration.Y)
        instance.edit_SE(last_iteration.SE)
        instance.edit_YN(last_iteration.YN)
        instance.edit_KK(last_iteration.KK)
        
        
        return (
            last_iteration.CHISQ,
            last_iteration.PHI,
            last_iteration.YN_PREV,
            instance
        )
        

    def __init__(self, IRET=0, NITER=1, NX=1, NY=1, PHILIMIT=0.1, NCORES=1, LIN=0):

        """
            Inputs
            ------
            @param NITER: int,
                Number of iterations in retrieval 
            @param PHILIMIT: real,
                Percentage convergence limit. If the percentage reduction of the cost function PHI
                is less than philimit then the retrieval is deemed to have converged.
            @param NY: int,
                Number of elements in measurement vector    
            @param NX: int,
                Number of elements in state vector
            @param NCORES: int,
                Number of cores available for parallel computations
            @param LIN: int,
                Flag indicating if information from previous retrievals is to be used.
                
                    lin = 0  indicates no previous retrievals
                    lin = 1  indicates that previous retrieval should be considered
                            and effect of retrieval errors accounted for
                    lin = 2  indicates that previous retrieval should be considered 
                            and used as a priori for current retrieval.
                    lin = 3  indicates that previous retrieval should be considered
                            and used as a priori for all parameters that match, and
                            used to fix all other parameters (including effect of 
                            propagation of retrieval errors).

            Attributes
            ----------
            @attribute PHI: real
                Current value of the Cost function
            @attribute CHISQ: real
                Current value of the reduced chi-squared
            @attribute Y: 1D array
                Measurement vector
            @attribute SE: 1D array
                Measurement covariance matrix
            @attribute YN: 1D array
                Modelled measurement vector
            @attribute XA: 1D array
                A priori state vector
            @attribute SA: 1D array
                A priori covariance matrix
            @attribute XN: 1D array
                Current state vector
            @attribute KK: 2D array
                Jacobian matrix
            @attribute DD: 2D array
                Gain matrix
            @attribute AA: 2D array
                Averaging kernels        
            @attribute SM: 2D array
                Measurement error covariance matrix
            @attribute SN: 2D array
                Smoothing error covariance matrix
            @attribute ST: 2D array
                Retrieved error covariance matrix (SN+SM)

            Methods
            -------
            OptimalEstimation.read_hdf5()
            OptimalEstimation.write_input_hdf5()
            OptimalEstimation.write_output_hdf5()
            OptimalEstimation.edit_Y()
            OptimalEstimation.edit_SE()
            OptimalEstimation.edit_YN()
            OptimalEstimation.edit_XA()
            OptimalEstimation.edit_SA()
            OptimalEstimation.edit_XN()
            OptimalEstimation.edit_KK()
            OptimalEstimation.calc_gain_matrix()
            OptimalEstimation.plot_bestfit()
        """

        #Input parameters
        self.IRET = IRET
        self.NITER = NITER
        self.NX = NX
        self.NY = NY
        self.PHILIMIT = PHILIMIT      
        self.NCORES = NCORES  
        self.LIN = LIN

        # Input the following profiles using the edit_ methods.
        self.KK = None #(NY,NX)
        self.DD = None #(NX,NY)
        self.AA = None #(NX,NX)
        self.SM = None #(NX,NX)
        self.SN = None #(NX,NX)
        self.ST = None #(NX,NX)
        self.Y= None #(NY)
        self.YN = None #(NY)
        self.SE = None #(NY,NY)
        self.XA = None #(NX)
        self.SA = None #(NX,NX)
        self.XN = None #(NX)
        
        # Output values, will be calculated when Optimal Estimation is performed
        self.PHI = None
        self.CHISQ = None

    def assess_input(self):
        """
        Assess whether the different variables have the correct dimensions and types
        """

        #Checking some common parameters to all cases
        assert np.issubdtype(type(self.IRET), np.integer) == True , \
            'IRET must be int'
        assert self.IRET == 0 , \
            'IRET must be =0 for now'

        #Checking some common parameters to all cases
        assert np.issubdtype(type(self.NITER), np.integer) == True , \
            'NITER must be int'
            
        #Checking some common parameters to all cases
        assert np.issubdtype(type(self.NCORES), np.integer) == True , \
            'NCORES must be int'
        assert self.NCORES >= 1 , \
            'NCORES must be >= 1'

        #Checking some common parameters to all cases
        assert np.issubdtype(type(self.PHILIMIT), np.float64) == True , \
            'IRET must be int'
        assert self.PHILIMIT > 0 , \
            'PHILIMIT must be >0'

    def write_input_hdf5(self,runname):
        """
        Write the Retrieval properties into an HDF5 file
        """

        import h5py

        #Assessing that all the parameters have the correct type and dimension
        self.assess_input()

        with h5py.File(runname+'.h5','a') as f:
            #Checking if Retrieval already exists
            if ('/Retrieval' in f)==True:
                del f['Retrieval']   #Deleting the Atmosphere information that was previously written in the file

            grp = f.create_group("Retrieval")

            dset = h5py_helper.store_data(grp, 'NITER', self.NITER)
            dset.attrs['title'] = "Maximum number of iterations"
            
            dset = h5py_helper.store_data(grp, 'NCORES', self.NCORES)
            dset.attrs['title'] = "Number of cores available for parallel computations"

            dset = h5py_helper.store_data(grp, 'PHILIMIT', self.PHILIMIT)
            dset.attrs['title'] = "Percentage convergence limit"
            dset.attrs['units'] = "%"

            dset = h5py_helper.store_data(grp, 'IRET', self.IRET)
            dset.attrs['title'] = "Retrieval engine type"
            if self.IRET==0:
                dset.attrs['type'] = "Optimal Estimation"


    def write_output_hdf5(self,runname,Variables,write_cov=True):
        """
        Write the Retrieval outputs into an HDF5 file
        """

        import h5py

        with h5py.File(runname+'.h5','a') as f:
            
            #Checking if Retrieval already exists
            if ('/Retrieval' in f)==True:
                del f['Retrieval']   #Deleting the Atmosphere information that was previously written in the file

            grp = f.create_group("Retrieval")

            dset = h5py_helper.store_data(grp, 'NITER', self.NITER)
            dset.attrs['title'] = "Maximum number of iterations"

            dset = h5py_helper.store_data(grp, 'PHILIMIT', self.PHILIMIT)
            dset.attrs['title'] = "Percentage convergence limit"
            dset.attrs['units'] = "%"

            dset = h5py_helper.store_data(grp, 'IRET', self.IRET)
            dset.attrs['title'] = "Retrieval engine type"
            if self.IRET==0:
                dset.attrs['type'] = "Optimal Estimation"

            #Optimal Estimation
            #####################################################################

            if self.IRET==0:
                
                dset = h5py_helper.store_data(f, 'Retrieval/Output/OptimalEstimation/PHI', data=self.PHI)
                dset.attrs['title'] = "'Cost' of retrieved state vector (calculated by cost function, is a balance of fitting modelled spectra and similarity of retrieved state vector to apriori values)."
                
                dset = h5py_helper.store_data(f, 'Retrieval/Output/OptimalEstimation/CHISQ', data=self.CHISQ)
                dset.attrs['title'] = "Goodness of fit between modelled spectra and measured spectra"
                
                dset = h5py_helper.store_data(f, 'Retrieval/Output/OptimalEstimation/NY', data=self.NY)
                dset.attrs['title'] = "Number of elements in measurement vector"

                dset = h5py_helper.store_data(f, 'Retrieval/Output/OptimalEstimation/Y', data=self.Y)
                dset.attrs['title'] = "Measurement vector"

                assert is_diagonal(self.SE), "Measurement vector covariance matrix must be diagonal"

                dset = h5py_helper.store_data(f, 'Retrieval/Output/OptimalEstimation/SE', data=np.sqrt(np.diagonal(self.SE)))
                dset.attrs['title'] = "Uncertainty in Measurement vector (is the square root of the diagonal of the Measurement covariance matrix, which is always a diagonal matrix)"

                dset = h5py_helper.store_data(f, 'Retrieval/Output/OptimalEstimation/YN', data=self.YN)
                dset.attrs['title'] = "Modelled measurement vector"
                
                if write_cov==True:

                    dset = h5py_helper.store_data(f, 'Retrieval/Output/OptimalEstimation/NX', data=self.NX)
                    dset.attrs['title'] = "Number of elements in state vector"

                    dset = h5py_helper.store_data(f, 'Retrieval/Output/OptimalEstimation/XN', data=self.XN)
                    dset.attrs['title'] = "Retrieved state vector"

                    dset = h5py_helper.store_data(f, 'Retrieval/Output/OptimalEstimation/SX', data=self.ST)
                    dset.attrs['title'] = "Retrieved covariance matrix"

                    dset = h5py_helper.store_data(f, 'Retrieval/Output/OptimalEstimation/XA', data=self.XA)
                    dset.attrs['title'] = "A priori state vector"

                    dset = h5py_helper.store_data(f, 'Retrieval/Output/OptimalEstimation/SA', data=self.SA)
                    dset.attrs['title'] = "A priori covariance matrix"
                    
                    dset = h5py_helper.store_data(f, 'Retrieval/Output/OptimalEstimation/KK', data=self.KK)
                    dset.attrs['title'] = "Jacobian matrix"
                    
                    dset = h5py_helper.store_data(f, 'Retrieval/Output/OptimalEstimation/AA', data=self.AA)
                    dset.attrs['title'] = "Averaging kernel"
                    
                    dset = h5py_helper.store_data(f, 'Retrieval/Output/OptimalEstimation/DD', data=self.DD)
                    dset.attrs['title'] = "Gain matrix"


            #Writing the parameters in the same form as the input .apr file
            APRPARAM = np.zeros((Variables.NXVAR.max(),Variables.NVAR))
            APRERRPARAM = np.zeros((Variables.NXVAR.max(),Variables.NVAR))
            RETPARAM = np.zeros((Variables.NXVAR.max(),Variables.NVAR))
            RETERRPARAM = np.zeros((Variables.NXVAR.max(),Variables.NVAR))
            ix = 0
            for ivar in range(Variables.NVAR):

                for i in range(Variables.NXVAR[ivar]):
                    
                    xa1 = self.XA[ix]
                    ea1 = np.sqrt(abs(self.SA[ix,ix]))
                    xn1 = self.XN[ix] if self.XN is not None else np.nan
                    en1 = np.sqrt(abs(self.ST[ix,ix])) if self.ST is not None else np.nan
                    if Variables.LX[ix]==1:
                        xa1 = np.exp(xa1)
                        ea1 = xa1*ea1
                        xn1 = np.exp(xn1)
                        en1 = xn1*en1

                    RETPARAM[i,ivar] = xn1
                    RETERRPARAM[i,ivar] = en1
                    APRPARAM[i,ivar] = xa1
                    APRERRPARAM[i,ivar] = ea1

                    ix = ix + 1

            RETPARAM = None if np.any(np.isnan(RETPARAM)) else RETPARAM
            RETERRPARAM = None if np.any(np.isnan(RETERRPARAM)) else RETERRPARAM

            dset = h5py_helper.store_data(f, 'Retrieval/Output/Parameters/NVAR', data=Variables.NVAR)
            dset.attrs['title'] = "Number of retrieved model parameterisations"

            dset = h5py_helper.store_data(f, 'Retrieval/Output/Parameters/NXVAR', data=Variables.NXVAR)
            dset.attrs['title'] = "Number of parameters associated with each model parameterisation"

            dset = h5py_helper.store_data(f, 'Retrieval/Output/Parameters/VARIDENT', data=Variables.VARIDENT)
            dset.attrs['title'] = "Variable parameterisation ID"

            dset = h5py_helper.store_data(f, 'Retrieval/Output/Parameters/VARPARAM', data=Variables.VARPARAM)
            dset.attrs['title'] = "Extra parameters required to model the parameterisations (not retrieved)"

            dset = h5py_helper.store_data(f, 'Retrieval/Output/Parameters/RETPARAM', data=RETPARAM)
            dset.attrs['title'] = "Retrieved parameters required to model the parameterisations"

            dset = h5py_helper.store_data(f, 'Retrieval/Output/Parameters/RETERRPARAM', data=RETERRPARAM)
            dset.attrs['title'] = "Uncertainty in the retrieved parameters required to model the parameterisations"

            dset = h5py_helper.store_data(f, 'Retrieval/Output/Parameters/APRPARAM', data=APRPARAM)
            dset.attrs['title'] = "A priori parameters required to model the parameterisations"

            dset = h5py_helper.store_data(f, 'Retrieval/Output/Parameters/APRERRPARAM', data=APRERRPARAM)
            dset.attrs['title'] = "Uncertainty in the a priori parameters required to model the parameterisations"


    def read_hdf5(self,runname):
        """
        Read the Retrieval properties from an HDF5 file
        """

        import h5py
        from archnemesis.helpers import h5py_helper
        

        with h5py.File(runname+'.h5','r') as f:

            #Checking if Surface exists
            e = "/Retrieval" in f
            if e==False:
                raise ValueError('error :: Retrieval is not defined in HDF5 file')
            else:

                self.NITER = h5py_helper.retrieve_data(f, 'Retrieval/NITER', np.int32)
                self.IRET = h5py_helper.retrieve_data(f, 'Retrieval/IRET', np.int32)
                self.PHILIMIT = h5py_helper.retrieve_data(f, 'Retrieval/PHILIMIT', np.float64)

                #Checking if Retrieval already exists
                if ('/Retrieval/Output' in f)==True:
                    self.PHI = h5py_helper.retrieve_data(f, 'Retrieval/Output/OptimalEstimation/PHI', np.float64)
                    self.CHISQ = h5py_helper.retrieve_data(f, 'Retrieval/Output/OptimalEstimation/CHISQ', np.float64)

                    self.NX = h5py_helper.retrieve_data(f, 'Retrieval/Output/OptimalEstimation/NX', np.int32)
                    self.NY = h5py_helper.retrieve_data(f, 'Retrieval/Output/OptimalEstimation/NY', np.int32)

                    self.XN = h5py_helper.retrieve_data(f, 'Retrieval/Output/OptimalEstimation/XN', np.array)
                    self.XA = h5py_helper.retrieve_data(f, 'Retrieval/Output/OptimalEstimation/XA', np.array)
                    self.ST = h5py_helper.retrieve_data(f, 'Retrieval/Output/OptimalEstimation/SX', np.array)
                    self.SA = h5py_helper.retrieve_data(f, 'Retrieval/Output/OptimalEstimation/SA', np.array)
                    self.KK = h5py_helper.retrieve_data(f, 'Retrieval/Output/OptimalEstimation/KK', np.array)
                    self.AA = h5py_helper.retrieve_data(f, 'Retrieval/Output/OptimalEstimation/AA', np.array)
                    self.DD = h5py_helper.retrieve_data(f, 'Retrieval/Output/OptimalEstimation/DD', np.array)
                    
                    self.YN = h5py_helper.retrieve_data(f, 'Retrieval/Output/OptimalEstimation/YN', np.array)
                    self.Y = h5py_helper.retrieve_data(f, 'Retrieval/Output/OptimalEstimation/Y', np.array)
                    y_error = h5py_helper.retrieve_data(f, 'Retrieval/Output/OptimalEstimation/SE', np.array)
                    self.SE = np.diagflat(y_error**2) if y_error is not None else None


    def edit_KK(self, KK_array):
        """
        Edit the Jacobian Matrix
        @param KK_array: 2D array
            Jacobian matrix
        """
        KK_array = np.array(KK_array)
        assert KK_array.shape == (self.NY, self.NX),\
            'KK should be NY by NX.'

        self.KK = KK_array

    def edit_Y(self, Y_array):
        """
        Edit the measurement vector
        @param Y_array: 1D array
            Measurement vector
        """
        Y_array = np.array(Y_array)
        assert len(Y_array) == (self.NY),\
            'Y should be NY.'

        self.Y = Y_array

    def edit_YN(self, YN_array):
        """
        Edit the modelled measurement vector
        @param YN_array: 1D array
            Modelled measurement vector
        """
        YN_array = np.array(YN_array)
        assert len(YN_array) == (self.NY),\
            'YN should be NY.'

        self.YN = YN_array

    def edit_SE(self, SE_array):
        """
        Edit the Measurement covariance matrix
        @param SE_array: 2D array
            Measurement covariance matrix
        """
        SE_array = np.array(SE_array)
        assert SE_array.shape == (self.NY, self.NY) or SE_array.shape == (1,1),\
            'SE should be NY by NY.'
        self.SE = SE_array

    def edit_XN(self, XN_array):
        """
        Edit the current state vector
        @param XN_array: 1D array
            State vector
        """
        XN_array = np.array(XN_array)
        assert len(XN_array) == (self.NX),\
            'XN should be NX.'
        self.XN = XN_array

    def edit_XA(self, XA_array):
        """
        Edit the a priori state vector
        @param XA_array: 1D array
            A priori State vector
        """
        XA_array = np.array(XA_array)
        assert len(XA_array) == (self.NX),\
            'XA should be NX.'
        self.XA = XA_array

    def edit_SA(self, SA_array):
        """
        Edit the A priori covariance matrix
        @param SA_array: 2D array
            A priori covariance matrix
        """
        SA_array = np.array(SA_array)
        assert SA_array.shape == (self.NX, self.NX),\
            'SA should be NX by NX.'
        self.SA = SA_array
    
    def calc_gain_matrix(self):
        """
        Calculate gain matrix and averaging kernels. Using the Rodgers form

            dd = sa * kk_T * (kk * sa * kk_T + se)^-1

        implemented via linear solves instead of explicit matrix inversion.
        """

        # Calculating the transpose of kk
        kt = self.KK.T  # (NX, NY)

        # Compute SA * K^T
        sa_kt = self.SA @ kt  # (NX, NY)

        # Compute the matrix in measurement space: M = K * SA * K^T + SE
        # SE may be full, diagonal, or 1x1 (broadcasted)
        M = self.KK @ sa_kt  # (NY, NY)
        M = M + self.SE      # broadcasting handles (1,1) case

        # Solve (M^T) * X^T = (SA * K^T)^T  ->  X = SA * K^T * M^{-1}
        # This avoids forming M^{-1} explicitly.
        RHS_T = sa_kt.T  # (NY, NX)
        X_T = np.linalg.solve(M.T, RHS_T)  # (NY, NX)
        self.DD = X_T.T  # (NX, NY)

        self.AA = self.DD @ self.KK

    def calc_phiret(self):
        """
        Calculate the retrieval cost function to be minimized in the optimal estimation
        framework, which combines departure from a priori and closeness to spectrum.
        """
        # residuals
        b = self.YN[:self.NY] - self.Y[:self.NY]
        d = self.XN[:self.NX] - self.XA[:self.NX]

        # Measurement part: (yn - y)^T * SE^{-1} * (yn - y)
        if self.SE.shape == (1, 1):
            # Scalar variance applied to all measurements: SE = sigma^2 * I
            sigma2 = float(self.SE[0, 0])
            measurement_diff_cost = float(np.dot(b, b) / sigma2)
        elif is_diagonal(self.SE):
            # Diagonal covariance
            sigma2_vec = np.diagonal(self.SE)
            measurement_diff_cost = float(np.dot(b / sigma2_vec, b))
        else:
            # General covariance
            e_meas = np.linalg.solve(self.SE, b)
            measurement_diff_cost = float(b.T @ e_meas)

        self.CHISQ = measurement_diff_cost / self.NY

        # A priori part: (xn - xa)^T * SA^{-1} * (xn - xa)
        e_apriori = np.linalg.solve(self.SA, d)
        apriori_diff_cost = float(d.T @ e_apriori)

        _lgr.warning(
            'calc_phiret: \n'
            f'    {measurement_diff_cost=}\n'
            f'    {apriori_diff_cost=}\n'
            f'    chisq={self.CHISQ}\n'
            f'    PHI={measurement_diff_cost+apriori_diff_cost}     [measurement_diff + apriori_diff]'
        )
        self.PHI = measurement_diff_cost + apriori_diff_cost
        
        assert not np.isnan(self.PHI), "PHI cannot be NAN"
        assert not np.isnan(self.CHISQ), "CHISQ cannot be NAN"
        

    def assess(self):
        """
        This subroutine assesses the retrieval matrices to see whether an exact retrieval may be expected.
        """

        #Calculating transpose of kk
        kt = np.transpose(self.KK)

        #Multiply sa*kt
        m = np.matmul(self.SA,kt)

        #Multiply kk*m so that a = kk*sa*kt
        a = np.matmul(self.KK,m)

        #Add se to a
        b = np.add(a,self.SE)

        #sum1 = 0.0
        #sum2 = 0.0
        #sum3 = 0.0
        #for i in range(self.NY):
        #    sum1 = sum1 + b[i,i]
        #    sum2 = sum2 + self.SE[i,i]
        #    sum3 = sum3 + b[i,i]/self.SE[i,i]

        sum1 = np.sum(np.diagonal(b))
        sum2 = np.sum(np.diagonal(self.SE))
        sum3 = np.sum(np.diagonal(b)/np.diagonal(self.SE))

        sum1 = sum1/self.NY
        sum2 = sum2/self.NY
        sum3 = sum3/self.NY
  
        _lgr.info('Assess:')
        _lgr.info('Average of diagonal elements of Kk*Sx*Kt : '+str(sum1))
        _lgr.info('Average of diagonal elements of Se : '+str(sum2))
        _lgr.info('Ratio = '+str(sum1/sum2))
        _lgr.info('Average of Kk*Sx*Kt/Se element ratio : '+str(sum3))
        if sum3 > 10.0:
            _lgr.info('******************* ASSESS WARNING *****************')
            _lgr.info('Insufficient constraint. Solution likely to be exact')
            _lgr.info('****************************************************')

    def calc_next_xn(self):
        """
        This subroutine performs the optimal estimation retrieval of the
        vector x from a set of measurements y and forward derivative matrix
        kk. The equation solved is (re: p147 of Houghton, Taylor and Rodgers):

                    xn+1 = x0 + dd*(y-yn) - aa*(x0 - xn)    
        """

        m1 = np.zeros([self.NY,1])
        m1[:,0] = self.Y - self.YN

        m2 = np.zeros([self.NX,1])
        m2[:,0] = self.XA - self.XN

        mp1 = np.matmul(self.DD,m1)
        mp2 = np.matmul(self.AA,m2)

        x_out = np.zeros(self.NX)

        x_out = self.XA + mp1[:self.NX,0] - mp2[:self.NX,0]
        
        return x_out

    def calc_serr(self,simple=False):
        """
         Calculates the error covariance matrices after the final iteration has been completed.

        The subroutine calculates the MEASUREMENT ERROR covariance matrix according to the 
        equation (re: p130 of Houghton, Taylor and Rodgers) :
               
                                  sm = dd*se*dd_T

        The subroutine calculates the SMOOTHING ERROR covariance matrix according to the equation:
  
                                  sn = (aa-I)*sx*(aa-I)_T  

        The subroutine also calculates the TOTAL ERROR matrix:

                                  st=sn+sm
        """

        #Multiplying dd*se
        if simple:
            a = self.DD*self.SE[0,0]
        else:
            a = np.matmul(self.DD,self.SE)

        #Multiplying a*dt so that dd*se*dt
        dt = np.transpose(self.DD)
        self.SM = np.matmul(a,dt)

        #Calculate aa-ii where I is a diagonal matrix
        b = deepcopy(self.AA)
        for i in range(self.NX):
            b[i,i] = b[i,i] - 1.0
        bt = np.transpose(b)

        #Multiply b*sa so that (aa-I)*sa
        c = np.matmul(b,self.SA)
  
        #Multiply c*bt so tthat (aa-I)*sx*(aa-I)_T  
        self.SN = np.matmul(c,bt)

        #Add sn and sm and get total retrieved error
        self.ST = np.add(self.SN,self.SM)

    def write_mre(self,runname,Variables,Measurement):
        """
        Write the results of an Optimal Estimation retrieval into the .mre file

        @param runname: str
            Name of the NEMESIS run
        @param Variables: class
            Python class describing the different parameterisations retrieved
        @param Measurement: class
            Python class descrbing the measurement and observation
        """
        print(f'{Variables.XN=}')

        #Opening file
        f = open(runname+'.mre','w')
    
        str1 = '! Total number of retrievals'
        nspec = 1
        f.write("\t" + str(nspec)+ "\t" + str1 + "\n")

        for ispec in range(nspec):
 
            #Writing first lines
            #ispec1 = ispec + 1
            str2 = '! ispec,ngeom,ny,nx,ny'
            f.write("\t %i %i %i %i %i \t %s \n" % (ispec,Measurement.NGEOM,self.NY,self.NX,self.NY,str2)) 
            str3 = 'Latitude, Longitude'
            f.write("\t %5.7f \t %5.7f \t %s \n" % (Measurement.LATITUDE,Measurement.LONGITUDE,str3)) 

            if Measurement.ISPACE==WaveUnitEnum.Wavenumber_cm: #Wavenumber space (cm-1)
                if Measurement.IFORM==SpectraUnitEnum.Radiance: #0
                    str4='Radiances expressed as nW cm-2 sr-1 (cm-1)-1'       
                    xfac=1.0e9
                elif Measurement.IFORM==SpectraUnitEnum.FluxRatio: #1
                    str4='F_plan/F_star Ratio of planet'
                    xfac = 1.0
                elif Measurement.IFORM==SpectraUnitEnum.TransitDepth: #2
                    str4='Transit depth: 100*Planet_area/Stellar_area'
                    xfac = 1.0
                elif Measurement.IFORM==SpectraUnitEnum.Integrated_spectral_power: #3
                    str4='Spectral Radiation of planet: W (cm-1)-1'
                    xfac=1.0e18
                elif Measurement.IFORM==SpectraUnitEnum.Atmospheric_transmission: #4
                    str4='Solar flux: W cm-2 (cm-1)-1'
                    xfac=1.0
                elif Measurement.IFORM==SpectraUnitEnum.Normalised_radiance: #5
                    str4='Transmission'
                    xfac=1.0
                elif Measurement.IFORM==SpectraUnitEnum.Normalised_radiance: #5
                    str4='Transmission'
                    xfac=1.0
                elif Measurement.IFORM==SpectraUnitEnum.Integrated_radiance: #6
                    str4='Integrated radiance over filter function / W cm-2 sr-1'
                    xfac=1.0
                else:
                    _lgr.warning(' in .mre :: IFORM not defined. Default=0')
                    str4='Radiances expressed as nW cm-2 sr-1 cm' 
                    xfac=1.0e9

            elif Measurement.ISPACE==WaveUnitEnum.Wavelength_um: #Wavelength space (um)

                if Measurement.IFORM==SpectraUnitEnum.Radiance: #0
                    str4='Radiances expressed as uW cm-2 sr-1 um-1'       
                    xfac=1.0e6
                elif Measurement.IFORM==SpectraUnitEnum.FluxRatio: #1
                    str4='F_plan/F_star Ratio of planet'
                    xfac = 1.0
                elif Measurement.IFORM==SpectraUnitEnum.TransitDepth: #2
                    str4='Transit depth: 100*Planet_area/Stellar_area'
                    xfac = 1.0
                elif Measurement.IFORM==SpectraUnitEnum.Integrated_spectral_power: #3
                    str4='Spectral Radiation of planet: W um-1'
                    xfac=1.0e18
                elif Measurement.IFORM==SpectraUnitEnum.Atmospheric_transmission: #4
                    str4='Solar flux: W cm-2 um-1'
                    xfac=1.0
                elif Measurement.IFORM==SpectraUnitEnum.Normalised_radiance: #5
                    str4='Transmission'
                    xfac=1.0
                elif Measurement.IFORM==SpectraUnitEnum.Integrated_radiance: #6
                    str4='Integrated radiance over filter function / W cm-2 sr-1'
                    xfac=1.0
                else:
                    _lgr.warning(' in .mre :: IFORM not defined. Default=0')
                    str4='Radiances expressed as uW cm-2 sr-1 um-1' 
                    xfac=1.0e6

            f.write(str4+"\n")

            #Writing spectra
            l = ['i','lambda','R_meas','error','%err','R_fit','%Diff']
            f.write("\t %s %s %s %s %s %s %s \n" % (l[0],l[1],l[2],l[3],l[4],l[5],l[6]))
            ioff = 0
            for igeom in range(Measurement.NGEOM):
                for iconv in range(Measurement.NCONV[igeom]):
                    i = ioff+iconv
                    err1 = np.sqrt(self.SE[i,i])
                    if self.Y[i] != 0.0:
                        xerr1 = abs(100.0*err1/self.Y[i])
                        relerr = abs(100.0*(self.Y[i]-self.YN[i])/self.Y[i])
                    else:
                        xerr1=-1.0
                        #relerr1=-1.0

                    if Measurement.IFORM==SpectraUnitEnum.Radiance: #0
                        strspec = "\t %4i %14.8f %15.8e %15.8e %7.2f %15.8e %9.5f \n"
                    elif Measurement.IFORM==SpectraUnitEnum.FluxRatio: #1
                        strspec = "\t %4i %10.4f %15.8e %15.8e %7.2f %15.8e %9.5f \n"
                    elif Measurement.IFORM==SpectraUnitEnum.TransitDepth: #2
                        strspec = "\t %4i %9.4f %12.6e %12.6e %6.2f %12.6e %6.2f \n"
                    elif Measurement.IFORM==SpectraUnitEnum.Integrated_spectral_power: #3
                        strspec = "\t %4i %10.4f %15.8e %15.8e %7.2f %15.8e %9.5f \n"
                    elif Measurement.IFORM in (SpectraUnitEnum.Atmospheric_transmission, SpectraUnitEnum.Normalised_radiance): #4, 5
                        strspec = "\t %4i %14.8f %15.8e %15.8e %7.2f %15.8e %9.5f \n"

                    f.write(strspec % (i+1,Measurement.VCONV[iconv,igeom],self.Y[i]*xfac,err1*xfac,xerr1,self.YN[i]*xfac,relerr))
                
                ioff = ioff + Measurement.NCONV[igeom]     

            #Writing a priori and retrieved state vectors
            str1 = '' 
            f.write(str1+"\n")
            f.write('nvar=    '+str(Variables.NVAR)+"\n")
            
            nxtemp = 0
            for ivar in range(Variables.NVAR):

                f.write('Variable '+str(ivar+1)+"\n")
                f.write("\t %i \t %i \t %i\n" % (Variables.VARIDENT[ivar,0],Variables.VARIDENT[ivar,1],Variables.VARIDENT[ivar,2]))
                f.write("%10.8e \t %10.8e \t %10.8e \t %10.8e \t %10.8e\n" % (Variables.VARPARAM[ivar,0],Variables.VARPARAM[ivar,1],Variables.VARPARAM[ivar,2],Variables.VARPARAM[ivar,3],Variables.VARPARAM[ivar,4]))

                l = ['i','ix','xa','sa_err','xn','xn_err']
                f.write("\t %s %s %s %s %s %s\n" % (l[0],l[1],l[2],l[3],l[4],l[5]))
                for ip in range(Variables.NXVAR[ivar]):
                    ix = nxtemp + ip 
                    xa1 = self.XA[ix]
                    ea1 = np.sqrt(abs(self.SA[ix,ix]))
                    xn1 = self.XN[ix]
                    en1 = np.sqrt(abs(self.ST[ix,ix]))
                    if Variables.LX[ix]==1:
                        xa1 = np.exp(xa1)
                        ea1 = xa1*ea1
                        xn1 = np.exp(xn1)
                        en1 = xn1*en1
                    
                    strx = "\t %4i %4i %12.5e %12.5e %12.5e %12.5e \n"
                    f.write(strx % (ip+1,ix+1,xa1,ea1,xn1,en1))

                nxtemp = nxtemp + Variables.NXVAR[ivar]  

        f.close()  

    def write_cov(self,runname,Variables,pickle=False):
        """
        Write information about the Optimal Estimation matrices into the .cov file

        @param runname: str
            Name of the NEMESIS run
        @param Variables: class
            Python class describing the different parameterisations retrieved
        """
        fname = runname+'.cov'
        if self.SM is None:
            _lgr.warn(f'Cannot write {fname} as some parameters are not initialised.')
            return

        if pickle==False:
            #Open file
            f = open(fname,'w')

            npro=1
            f.write("%i %i\n" % (npro,Variables.NVAR))

            for ivar in range(Variables.NVAR):
                f.write("%i \t %i \t %i\n" % (Variables.VARIDENT[ivar,0],Variables.VARIDENT[ivar,1],Variables.VARIDENT[ivar,2]))
                f.write("%10.8e \t %10.8e \t %10.8e \t %10.8e \t %10.8e\n" % (Variables.VARPARAM[ivar,0],Variables.VARPARAM[ivar,1],Variables.VARPARAM[ivar,2],Variables.VARPARAM[ivar,3],Variables.VARPARAM[ivar,4]))

            f.write("%i %i\n" % (self.NX,self.NY))

            for i in range(self.NX):
                for j in range(self.NX):
                    f.write("%10.8e\n" % (self.SA[i,j]))
                for j in range(self.NX):
                    f.write("%10.8e\n" % (self.SM[i,j]))
                for j in range(self.NX):
                    f.write("%10.8e\n" % (self.SN[i,j]))
                for j in range(self.NX):
                    f.write("%10.8e\n" % (self.ST[i,j]))

            for i in range(self.NX):
                for j in range(self.NX):
                    f.write("%10.8e\n" % (self.AA[i,j]))

            for i in range(self.NX):
                for j in range(self.NY):
                    f.write("%10.8e\n" % (self.DD[i,j]))

            for i in range(self.NY):
                for j in range(self.NX):
                    f.write("%10.8e\n" % (self.KK[i,j]))

            for i in range(self.NY):
                f.write("%10.8e\n" % (self.SE[i,i]))

            f.close() 

        else:

            import pickle
            filehandler = open(runname+'.cov',"wb")
            pickle.dump(self,filehandler,pickle.HIGHEST_PROTOCOL)

    def read_cov(self,runname,Variables=None,pickle=False):
        """
        Write information about the Optimal Estimation matrices into the .cov file

        @param runname: str
            Name of the NEMESIS run
        @param Variables: class
            Python class describing the different parameterisations retrieved
        """

        if pickle==False:
            if Variables==None:
                Variables=Variables_0()
        
            f = open(runname+'.cov','r')

            #Reading variables that were retrieved
            tmp = np.fromfile(f,sep=' ',count=2,dtype='int')
            npro = int(tmp[0])
            nvar = int(tmp[1])

            varident = np.zeros([nvar,3],dtype='int')
            varparam = np.zeros([nvar,5],dtype='int')
            for i in range(nvar):
                tmp = np.fromfile(f,sep=' ',count=3,dtype='int')
                varident[i,:] = tmp[:]

                tmp = np.fromfile(f,sep=' ',count=5,dtype='float')
                varparam[i,:] = tmp[:] 

            Variables.NVAR = nvar
            Variables.VARIDENT = varident
            Variables.VARPARAM = varparam
            Variables.calc_NXVAR(npro)

            #Reading optimal estimation matrices
            tmp = np.fromfile(f,sep=' ',count=2,dtype='int')
            nx = int(tmp[0])
            ny = int(tmp[1])

            sa = np.zeros([nx,nx])
            sm = np.zeros([nx,nx])
            sn = np.zeros([nx,nx])
            st = np.zeros([nx,nx])
            aa = np.zeros([nx,nx])
            dd = np.zeros([nx,ny])
            kk = np.zeros([ny,nx])
            se = np.zeros([ny,ny])
            for i in range(nx):
                for j in range(nx):
                    tmp = np.fromfile(f,sep=' ',count=1,dtype='float')
                    sa[i,j] = tmp[0]
                for j in range(nx):
                    tmp = np.fromfile(f,sep=' ',count=1,dtype='float')
                    sm[i,j] = tmp[0]
                for j in range(nx):
                    tmp = np.fromfile(f,sep=' ',count=1,dtype='float')
                    sn[i,j] = tmp[0]
                for j in range(nx):
                    tmp = np.fromfile(f,sep=' ',count=1,dtype='float')
                    st[i,j] = tmp[0]


            for i in range(nx):
                for j in range(nx):
                    tmp = np.fromfile(f,sep=' ',count=1,dtype='float')
                    aa[i,j] = tmp[0]


            for i in range(nx):
                for j in range(ny):
                    tmp = np.fromfile(f,sep=' ',count=1,dtype='float')
                    dd[i,j] = tmp[0]


            for i in range(ny):
                for j in range(nx):
                    tmp = np.fromfile(f,sep=' ',count=1,dtype='float')
                    kk[i,j] = tmp[0]

            for i in range(ny):
                tmp = np.fromfile(f,sep=' ',count=1,dtype='float')
                se[i,i] = tmp[0]

            f.close()

            self.NX = nx
            self.NY = ny
            self.edit_SA(sa)
            self.edit_SE(se)
            self.SM = sm
            self.SN = sn
            self.ST = st
            self.DD = dd
            self.AA = aa
            self.edit_KK(kk)

        else:

            import pickle

            filen = open(runname+'.cov','rb')
            pickleobj = pickle.load(filen)
            self.NX = pickleobj.NX
            self.NY = pickleobj.NY
            self.SA = pickleobj.SA
            self.SE = pickleobj.SE
            self.SM = pickleobj.SM
            self.SN = pickleobj.SN
            self.ST = pickleobj.ST
            self.DD = pickleobj.DD
            self.AA = pickleobj.AA
            self.KK = pickleobj.KK

    def write_raw(self,runname,Variables,Atmosphere):
        """
        Write the raw fitted state vectors and covariance matrices.
        These are output in case the results of previous retrievals
        (including retrieval errors) are required in later retrievals,
        in which case this file is renamed as <runname>.pre.        

        @param runname: str
            Name of the NEMESIS run
        @param Variables: class
            Python class describing the different parameterisations retrieved
        @param Measurement: class
            Python class descrbing the measurement and observation
        """

        #Opening file
        f = open(runname+'.raw','w')

        str1 = '! Total number of retrievals'
        nspec = 1
        f.write(str(nspec)+ "\t" + str1 + "\n")

        for ispec in range(nspec):
            
            #Writing first lines
            #ispec1 = ispec + 1
            str2 = '! ispec'
            f.write("%i \t %s \n" % (ispec,str2)) 
            str3 = '! Latitude, Longitude'
            f.write("%5.7f \t %5.7f \t %s \n" % (Atmosphere.LATITUDE,Atmosphere.LONGITUDE,str3)) 
            str3 = '! npro,ngas,ndust,nlocations,nvar'
            f.write("%i \t %i \t %i \t %i \t %i \t %s \n" % (Atmosphere.NP,Atmosphere.NVMR,Atmosphere.NDUST,Atmosphere.NLOCATIONS,Variables.NVAR,str3)) 

            for ivar in range(Variables.NVAR):
                f.write(str(ivar+1)+"   ! ivar \n")
                f.write("%i \t %i \t %i\n" % (Variables.VARIDENT[ivar,0],Variables.VARIDENT[ivar,1],Variables.VARIDENT[ivar,2]))
                f.write("%10.8e \t %10.8e \t %10.8e \t %10.8e \t %10.8e\n" % (Variables.VARPARAM[ivar,0],Variables.VARPARAM[ivar,1],Variables.VARPARAM[ivar,2],Variables.VARPARAM[ivar,3],Variables.VARPARAM[ivar,4]))

            str2 = '! nx'
            f.write("%i \t %s \n" % (self.NX,str2))
                
            for i in range(self.NX):
                f.write("%10.8e \t %i \t %i \n" % (self.XN[i],Variables.LX[i],Variables.NUM[i]))
                
            for i in range(self.NX):
                for j in range(self.NX):
                    f.write("%10.8e\n" % (self.ST[i,j]))
            
        f.close()


    def plot_K(self):
        """
        Function to plot the Jaxobian matrix
        """

        from mpl_toolkits.axes_grid1 import make_axes_locatable

        fig,ax1 = plt.subplots(1,1,figsize=(10,3))
        ax1.set_title('Jacobian Matrix')
        # Center limits around zero
        vmin = np.nanmin(self.KK)
        vmax = np.nanmax(self.KK)
        centered_limit = max(abs(vmin),abs(vmax))
        
        im = ax1.imshow(np.transpose(self.KK),aspect='auto',origin='lower',cmap='jet', vmin=-centered_limit, vmax=centered_limit)
        divider = make_axes_locatable(ax1)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        cbar = plt.colorbar(im, cax=cax)
        cbar.set_label('Gradients (dR/dx)')
        ax1.set_ylabel('state vector element #')
        ax1.set_xlabel('measurement vector element #')
        ax1.grid()
        plt.tight_layout()
        plt.show()

    def plot_bestfit(self):
        """
        Function to plot the comparison between modelled and measured spectra
        """


        #fig,ax1 = plt.subplots(1,1,figsize=(10,3))
        plt.figure(figsize=(10,4))
        ax1 = plt.subplot2grid((2,3),(0,0),rowspan=1,colspan=2)
        ax1.set_title('Measured and modelled spectra')
        ax2 = plt.subplot2grid((2,3),(1,0),rowspan=1,colspan=2)
        ax2.set_title('Spectra residual')

        ax3 = plt.subplot2grid((2,3),(0,2),rowspan=1,colspan=1)
        ax3.set_title('apriori and retrieved state vector')
        ax4 = plt.subplot2grid((2,3),(1,2),rowspan=1,colspan=1)
        ax4.set_title('state vector residual')
        
        ax1.plot(range(self.NY),self.Y,c='black',label='Measured spectra', alpha=0.6)
        ax1.plot(range(self.NY),self.YN,c='tab:red',label='Modelled spectra', alpha=0.6)
        ax1.set_xlabel('Measurement vector element #')
        ax1.set_ylabel('Radiance')
        ax1.grid()
        ax1.legend()
        
        ax2.plot(range(self.NY),self.Y-self.YN,c='tab:red', alpha=0.6)
        ax2.set_xlabel('Measurement vector element #')
        ax2.set_ylabel('Residual Radiance')
        ax2.grid()

        ax3.plot(range(self.NX),self.XA,c='black',label='Apriori state vector', alpha=0.6)
        ax3.plot(range(self.NX),self.XN,c='tab:red',label='Retrieved state vector', alpha=0.6)
        ax3.set_xlabel('State vector element #')
        ax3.set_ylabel('State vector element value')
        ax3.grid()
        ax3.legend()

        ax4.plot(range(self.NX),self.XA-self.XN,c='tab:red', alpha=0.6)
        ax4.set_xlabel('State vector element #')
        ax4.set_ylabel('Residual value of state vector element')
        ax4.grid()
        
        plt.tight_layout()
        plt.show()




###############################################################################################
###############################################################################################
#   OPTIMAL ESTIMATION CONVERGENCE LOOP
###############################################################################################
###############################################################################################

def coreretOE(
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
        NITER=10,
        PHILIMIT=0.1,
        LIN=0,
        NCores=1,
        nemesisSO=False,
        nemesisL=False,
        nemesisdisc=False,
        nemesisPT=False,
        nemesisC=False,
        write_itr=False,
        return_forward_model=False,
        return_phi_and_chisq_history=False,
) -> \
    OptimalEstimation_0                                                  \
    | tuple[OptimalEstimation_0, ForwardModel_0]                         \
    | tuple[OptimalEstimation_0, np.ndarray, np.ndarray]                 \
    | tuple[OptimalEstimation_0, ForwardModel_0, np.ndarray, np.ndarray] \
:


    """
        FUNCTION NAME : coreretOE()
        
        DESCRIPTION : 

            This subroutine runs the Optimal Estimation iterarive algorithm to solve the inverse
            problem and find the set of parameters that fit the spectral measurements and are closest
            to the a priori estimates of the parameters.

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
            Telluric :: Python class defining the parameters to calculate the telluric absorption

        OPTIONAL INPUTS:

            NITER :: Number of iterations in retrieval
            PHILIMIT :: Percentage convergence limit. If the percentage reduction of the cost function PHI
                        is less than philimit then the retrieval is deemed to have converged.

            nemesisSO :: If True, it indicates that the retrieval is for a solar occultation observation
            nemesisdisc :: If True, it indicates that the retrieval is for a disc-averaged observation
            nemesisPT :: If True, it indicates that the retrieval is for a primary transit observation
            nemesisC :: If True, forward models compute all geometries at once (multiple scattering)
                         for solar occultation observations.
            
            return_forward_model :: if True will return the ForwardModel as well as the OptimalEstimation.

        OUTPUTS :

            OptimalEstimation :: Python class defining all the variables required as input or output
                                 from the Optimal Estimation retrieval
            
            ForwardModel : ForwardModel_0 [optional, included when `return_forward_model==True`]
                ForwardModel_0 instance used to compute the optimal estimation result.
            
            phi_history : np.ndarray [optional, included when `return_phi_and_chisq_history==True`]
                The value of the cost function calculated each iteration.
            
            chisq_history : np.ndarray [optional, included when `return_phi_and_chisq_history==True`]
                The value of the chisq fit of modelled spectra to measured spectra calculated each iteration.
 
        CALLING SEQUENCE:
        
            OptimalEstimation = coreretOE(runname,Variables,Measurement,Atmosphere,Spectroscopy,Scatter,Stellar,Surface,Layer,Telluric)
 
        MODIFICATION HISTORY : Juan Alday (06/08/2021)

    """
    
    ForwardModel = ForwardModel_0(
        runname=runname, 
        Atmosphere=Atmosphere,
        Surface=Surface,
        Measurement=Measurement,
        Spectroscopy=Spectroscopy,
        Stellar=Stellar,
        Scatter=Scatter,
        CIA=CIA,
        Layer=Layer,
        Variables=Variables,
        Telluric=Telluric,
        NCores=NCores,
    )

    return coreretOE_impl(
        runname,
        ForwardModel,
        NITER = NITER,
        PHILIMIT = PHILIMIT,
        LIN = LIN,
        nemesisSO = nemesisSO,
        nemesisL = nemesisL,
        nemesisdisc = nemesisdisc,
        nemesisPT = nemesisPT,
        nemesisC = nemesisC,
        write_itr = write_itr,
        return_forward_model = return_forward_model,
        return_phi_and_chisq_history = return_phi_and_chisq_history,
    )




def coreretOE_impl(
        runname,
        ForwardModel,
        NITER=10,
        PHILIMIT=0.1,
        LIN=0,
        nemesisSO=False,
        nemesisL=False,
        nemesisdisc=False,
        nemesisPT=False,
        nemesisC=False,
        write_itr=False,
        return_forward_model=False,
        return_phi_and_chisq_history=False,
) -> \
    OptimalEstimation_0                                                  \
    | tuple[OptimalEstimation_0, ForwardModel_0]                         \
    | tuple[OptimalEstimation_0, np.ndarray, np.ndarray]                 \
    | tuple[OptimalEstimation_0, ForwardModel_0, np.ndarray, np.ndarray] \
:


    """
        FUNCTION NAME : coreretOE()
        
        DESCRIPTION : 

            This subroutine runs the Optimal Estimation iterarive algorithm to solve the inverse
            problem and find the set of parameters that fit the spectral measurements and are closest
            to the a priori estimates of the parameters.

        INPUTS :
       
            runname :: Name of the Nemesis run
            ForwardModel :: The ForwardModel_0 instance to use for this calculation

        OPTIONAL INPUTS:

            NITER :: Number of iterations in retrieval
            PHILIMIT :: Percentage convergence limit. If the percentage reduction of the cost function PHI
                        is less than philimit then the retrieval is deemed to have converged.

            nemesisSO :: If True, it indicates that the retrieval is for a solar occultation observation
            nemesisdisc :: If True, it indicates that the retrieval is for a disc-averaged observation
            nemesisPT :: If True, it indicates that the retrieval is for a primary transit observation
            nemesisC :: If True, forward models compute all geometries at once (multiple scattering)
                         for solar occultation observations.
            
            return_forward_model :: if True will return the ForwardModel as well as the OptimalEstimation.

        OUTPUTS :

            OptimalEstimation :: Python class defining all the variables required as input or output
                                 from the Optimal Estimation retrieval
            
            ForwardModel : ForwardModel_0 [optional, included when `return_forward_model==True`]
                ForwardModel_0 instance used to compute the optimal estimation result.
            
            phi_history : np.ndarray [optional, included when `return_phi_and_chisq_history==True`]
                The value of the cost function calculated each iteration.
            
            chisq_history : np.ndarray [optional, included when `return_phi_and_chisq_history==True`]
                The value of the chisq fit of modelled spectra to measured spectra calculated each iteration.
 
        CALLING SEQUENCE:
        
            OptimalEstimation = coreretOE(runname,Variables,Measurement,Atmosphere,Spectroscopy,Scatter,Stellar,Surface,Layer,Telluric)
 
        MODIFICATION HISTORY : Juan Alday (06/08/2021)

    """
    fitr=None # <runname>.itr FILE object, will be populated later if required
    
    # Reset the warning flag each time we do a retrieval
    ForwardModel.reset_DONE_GAS_SPECTROSCOPY_DATA_WARNING_ONCE_FLAG()

    #Creating class and including inputs
    #############################################

    OptimalEstimation = OptimalEstimation_0()

    OptimalEstimation.NITER = NITER
    OptimalEstimation.PHILIMIT = PHILIMIT
    OptimalEstimation.LIN = LIN
    OptimalEstimation.NCORES = ForwardModel.NCores
    OptimalEstimation.NX = ForwardModel.Variables.NX
    OptimalEstimation.NY = ForwardModel.Measurement.NY
    OptimalEstimation.edit_XA(ForwardModel.Variables.XA)
    OptimalEstimation.edit_XN(ForwardModel.Variables.XN)
    OptimalEstimation.edit_SA(ForwardModel.Variables.SA)
    OptimalEstimation.edit_Y(ForwardModel.Measurement.Y)
    OptimalEstimation.edit_SE(ForwardModel.Measurement.SE)
    
    simple = False
    if ForwardModel.Measurement.SE.shape[0] == 1 and ForwardModel.Measurement.SE.shape[1] == 1:
        simple = True
        
    phi_history = np.full((NITER+1,), fill_value=np.nan)
    chisq_history = np.full((NITER+1,), fill_value=np.nan)
    state_vector_history = np.full((NITER+1, OptimalEstimation.NX), fill_value=np.nan)
    
    progress_file = 'progress.txt'
    if NITER>0:
        progress_w_iter = max(4, int(np.ceil(np.log10(NITER))))
    else:
        progress_w_iter = 4
    progress_iter_states = {
        'initial' : 'PHI INITIAL     ',
        True      : 'PHI REDUCED     ',
        False     : 'PHI INCREASED   '
    }
    progress_fmt = f'{{:0{progress_w_iter}}} | {{}} | {{:09.3E}} | {{:09.3E}} | {{}}\n'
    progress_head = ('iter' + ('' if progress_w_iter <= 4 else ' '*(progress_w_iter-4))
        +' | iter_state      '
        +' | phi      '
        +' | chisq    '
        +' | state vector '
        +'\n'
    )
    progress_first_dedent = 40+len(progress_head) - 14
    progress_state_vector_wrapper = textwrap.TextWrapper(
        width = 120,
        expand_tabs = True,
        tabsize = 4,
        initial_indent = ' '*progress_first_dedent,
        subsequent_indent = ' '*40+'-'*progress_w_iter + ' | '+'-'*16+' | '+'-'*9+' | '+'-'*9+' | ',
    )
    get_progress_entry_for_terminal = lambda *args: progress_fmt.format(*args[:-1], progress_state_vector_wrapper.fill(' '.join((f'{x:09.3E}' for x in args[-1])))[progress_first_dedent:])
    get_progress_entry_for_file = lambda *args: progress_fmt.format(*args[:-1], ' '.join((f'{x:09.3E}' for x in args[-1])))
    

    _lgr.info(f'coreretOE :: Starting OptimalEstimation retrieval with NITER={OptimalEstimation.NITER} PHILIMIT={OptimalEstimation.PHILIMIT} NCORES={OptimalEstimation.NCORES}')

    #Opening .itr file
    #################################################################

    if write_itr and (OptimalEstimation.NITER>0):
        fitr = open(runname+'.itr','w')

    #Calculate the first measurement vector and jacobian matrix
    #################################################################

    _lgr.info('nemesis :: Calculating Jacobian matrix KK')
    YN,KK = ForwardModel.jacobian_nemesis(NCores=ForwardModel.NCores,nemesisSO=nemesisSO,nemesisL=nemesisL,nemesisdisc=nemesisdisc,nemesisPT=nemesisPT,nemesisC=nemesisC)
    
    OptimalEstimation.edit_YN(YN)
    OptimalEstimation.edit_KK(KK)

    #Calculate gain matrix and average kernels
    #################################################################

    _lgr.info('nemesis :: Calculating gain matrix')
    OptimalEstimation.calc_gain_matrix()

    #Calculate initial value of cost function phi
    #################################################################

    _lgr.info('nemesis :: Calculating cost function')
    OptimalEstimation.calc_phiret()

    OPHI = OptimalEstimation.PHI
    _lgr.info('chisq/ny = '+str(OptimalEstimation.CHISQ))
    
    phi_history[0] = OPHI
    chisq_history[0] = OptimalEstimation.CHISQ
    state_vector_history[0,:] = OptimalEstimation.XN
    
    progress_args = (0, progress_iter_states['initial'], OptimalEstimation.PHI, OptimalEstimation.CHISQ, OptimalEstimation.XN)
    progress_lgr.info(f'\t{progress_head}')
    progress_lgr.info(f'\t{get_progress_entry_for_terminal(*progress_args)}')
            
    with open(progress_file, 'w') as f:
        f.write(progress_head)
        f.write(get_progress_entry_for_file(*progress_args))

    #Assessing whether retrieval is going to be OK
    #################################################################
    if not simple:
        OptimalEstimation.assess()

    #Run retrieval for each iteration
    #################################################################

    #Initializing some variables
    alambda = 1.0   #Marquardt-Levenberg-type 'braking parameter'
    XN1 = deepcopy(OptimalEstimation.XN)
    YN1 = deepcopy(OptimalEstimation.YN)

    successful_iteration = False
    n_successful_iterations = 0

    for it in range(OptimalEstimation.NITER):
        successful_iteration = False
        _lgr.info('nemesis :: Iteration '+str(it)+'/'+str(OptimalEstimation.NITER))

        #Writing into .itr file
        ####################################
        if fitr is not None:
            fitr.write(f'{OptimalEstimation.NX}    {OptimalEstimation.NY}    {OptimalEstimation.NITER}    {it}\n')
            fitr.write(f'{OptimalEstimation.CHISQ:09.4E}    {OptimalEstimation.PHI:09.4E}\n')
            fitr.write('    '.join(f'{xn1:09.4E}' for xn1 in XN1) + '\n')
            fitr.write('    '.join(f'{xa:09.4E}' for xa in OptimalEstimation.XA) + '\n')
            fitr.write('    '.join(f'{y:09.4E}' for y in OptimalEstimation.Y) + '\n')
            fitr.write('    '.join(f'{se:09.4E}' for se in np.diag(OptimalEstimation.SE)) + '\n')
            fitr.write('    '.join(f'{yn1:09.4E}' for yn1 in YN1) + '\n')
            fitr.write('    '.join(f'{yn:09.4E}' for yn in OptimalEstimation.YN) + '\n')
            for i in range(OptimalEstimation.NX):
                fitr.write('    '.join(f'{kk:09.4E}' for kk in OptimalEstimation.KK[:,i]) + '\n')
            fitr.write('\n')


        #Calculating next state vector
        #######################################

        _lgr.info('nemesis :: Calculating next iterated state vector')
        X_OUT = OptimalEstimation.calc_next_xn()

        check_marquardt_brake = True
        while check_marquardt_brake: #We continue in this while loop until we do not find problems with the state vector
            
            if alambda > 1E30:
                raise ValueError('error in nemesis :: Death spiral in braking parameters - stopping')
            
            check_marquardt_brake = False
            
            XN1 = OptimalEstimation.XN + (X_OUT-OptimalEstimation.XN)/(1.0+alambda)
            
            if np.any(((XN1 > 85) | (XN1 < -85)) & (ForwardModel.Variables.LX==1)):
                _lgr.info('nemesis :: log(number gone out of range) --- increasing brake')
                alambda *= 10
                check_marquardt_brake = True
            
            else:
                #Check to see if any VMRs or other parameters have gone negative.
                Variables1 = deepcopy(ForwardModel.Variables)
                Variables1.XN = XN1

                ForwardModel1 = ForwardModel_0(
                    runname=runname, 
                    Atmosphere=ForwardModel.Atmosphere,
                    Surface=ForwardModel.Surface,
                    Measurement=ForwardModel.Measurement,
                    Spectroscopy=ForwardModel.Spectroscopy,
                    Stellar=ForwardModel.Stellar,
                    Scatter=ForwardModel.Scatter,
                    CIA=ForwardModel.CIA,
                    Layer=ForwardModel.Layer,
                    Telluric=ForwardModel.Telluric,
                    Variables=ForwardModel.Variables1,
                    NCores=ForwardModel.NCores,
                )
                ForwardModel1.subprofretg()

                if np.any(ForwardModel1.AtmosphereX.T < 0.0):
                    _lgr.info('nemesis :: Temperature has gone negative --- increasing brake')
                    alambda *= 10
                    check_marquardt_brake = True


        #Calculate test spectrum using trial state vector xn1. 
        #Put output spectrum into temporary spectrum yn1 with
        #temporary kernel matrix kk1. Does it improve the fit? 
        ForwardModel.Variables.edit_XN(XN1)
        _lgr.info('nemesis :: Calculating Jacobian matrix KK')

        YN1,KK1 = ForwardModel.jacobian_nemesis(NCores=ForwardModel.NCores,nemesisSO=nemesisSO,nemesisL=nemesisL,nemesisdisc=nemesisdisc,nemesisPT=nemesisPT,nemesisC=nemesisC)

        OptimalEstimation1 = deepcopy(OptimalEstimation)
        OptimalEstimation1.edit_YN(YN1)
        OptimalEstimation1.edit_XN(XN1)
        OptimalEstimation1.edit_KK(KK1)
        OptimalEstimation1.calc_phiret()
        _lgr.info('chisq/ny = '+str(OptimalEstimation1.CHISQ))

        #Does the trial solution fit the data better?
        if (OptimalEstimation1.PHI <= OPHI):
            _lgr.info('Successful iteration. Updating xn,yn and kk')
            successful_iteration = True
            n_successful_iterations += 1
            
            OptimalEstimation.edit_XN(XN1)
            OptimalEstimation.edit_YN(YN1)
            OptimalEstimation.edit_KK(KK1)
            ForwardModel.Variables.edit_XN(XN1)

            #Now calculate the gain matrix and averaging kernels
            OptimalEstimation.calc_gain_matrix()

            #Updating the cost function
            OptimalEstimation.calc_phiret()

            #Has the solution converged?
            tphi = 100.0*(OPHI-OptimalEstimation.PHI)/OPHI
            if (tphi>=0.0 and tphi<=OptimalEstimation.PHILIMIT and alambda<1.0):
                _lgr.info(f'Previous phi = {OPHI}')
                _lgr.info(f'Current phi = {OptimalEstimation.PHI}')
                _lgr.info(f'Current phi as percentage of previous: {tphi}')
                _lgr.info(f'Percentage convergence limit: {OptimalEstimation.PHILIMIT}')
                _lgr.info('Phi has converged')
                _lgr.info('Terminating retrieval')
                break
            else:
                OPHI=OptimalEstimation.PHI
                alambda = alambda*0.3  #reduce Marquardt brake

        else:
            #Leave xn and kk alone and try again with more braking
            alambda *= 10.0  #increase Marquardt brake
        
        if successful_iteration:
            phi_history[n_successful_iterations] = OptimalEstimation.PHI
            chisq_history[n_successful_iterations] = OptimalEstimation.CHISQ
            state_vector_history[n_successful_iterations,:] = OptimalEstimation.XN
        
        progress_args = (it, progress_iter_states[successful_iteration], OptimalEstimation.PHI, OptimalEstimation.CHISQ, OptimalEstimation.XN)
        progress_lgr.info(f'\t{progress_head}')
        progress_lgr.info(f'\t{get_progress_entry_for_terminal(*progress_args)}')
                
        with open(progress_file, 'a') as f:
            f.write(get_progress_entry_for_file(*progress_args))
    
    _lgr.info('coreretOE :: Completed Optimal Estimation retrieval. Showing phi and chisq evolution')
    with open('phi_chisq.txt', 'w') as f:
        if NITER>0:
            w_iter = max(4, int(np.ceil(np.log10(NITER))))
        else:
            w_iter = 4
        fmt = f'{{:0{w_iter}}} | {{:09.3E}} | {{:09.3E}} | {{}}\n'
        head = ('iter' + ('' if w_iter <= 4 else ' '*(w_iter-4))
            +' | phi      '
            +' | chisq    '
            +' | state vector '
            +'\n'
        )
        f.write(head)
        for i,(p,c,sv) in enumerate(zip(phi_history, chisq_history, state_vector_history)):
            if i >= n_successful_iterations:
                break
            line = fmt.format(i, p, c, ' '.join((f'{x:09.3E}' for x in sv)))
            f.write(line)
    
    # Output to the terminal as well
    with open('phi_chisq.txt', 'r') as f:
        _lgr.info('\n'+f.read())
    

    #Writing into .itr file for final iteration
    ####################################
    if fitr is not None:
        fitr.write(f'{OptimalEstimation.NX}    {OptimalEstimation.NY}    {OptimalEstimation.NITER}    {it+1}\n')
        fitr.write(f'{OptimalEstimation.CHISQ:09.4E}    {OptimalEstimation.PHI:09.4E}\n')
        fitr.write('    '.join(f'{xn1:09.4E}' for xn1 in XN1) + '\n')
        fitr.write('    '.join(f'{xa:09.4E}' for xa in OptimalEstimation.XA) + '\n')
        fitr.write('    '.join(f'{y:09.4E}' for y in OptimalEstimation.Y) + '\n')
        fitr.write('    '.join(f'{se:09.4E}' for se in np.diag(OptimalEstimation.SE)) + '\n')
        fitr.write('    '.join(f'{yn1:09.4E}' for yn1 in YN1) + '\n')
        fitr.write('    '.join(f'{yn:09.4E}' for yn in OptimalEstimation.YN) + '\n')
        for i in range(OptimalEstimation.NX):
            fitr.write('    '.join(f'{kk:09.4E}' for kk in OptimalEstimation.KK[:,i]) + '\n')
        fitr.write('\n')

    #Calculating output parameters
    ######################################################

    #Calculating retrieved covariance matrices
    OptimalEstimation.calc_serr(simple)

    #Make sure errors stay as a priori for kiter < 0
    if OptimalEstimation.NITER<0:
        OptimalEstimation.ST = deepcopy(OptimalEstimation.SA)

    #Closing .itr file
    if fitr is not None:
        fitr.close()
        fitr = None

    #Writing the contribution of each gas to .gcn file
    #if nemesisSO==True:
    #    calc_gascn(runname,Variables,Measurement,Atmosphere,Spectroscopy,Scatter,Stellar,Surface,CIA,Layer)
    
    result = (OptimalEstimation,)
    
    if return_forward_model:
        result = *result, ForwardModel
        
    if return_phi_and_chisq_history:
        result = *result, phi_history, chisq_history
    
    return result[0] if len(result) == 1 else result