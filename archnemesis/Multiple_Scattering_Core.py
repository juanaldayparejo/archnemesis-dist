#!/usr/local/bin/python3
# -*- coding: utf-8 -*-
#
# archNEMESIS - Python implementation of the NEMESIS radiative transfer and retrieval code
# Multiple_Scattering_Core.py - Core functions for multiple scattering calculations.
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

"""
Multiple scattering in a plane-parallel atmosphere with the adding-doubling method (Plass et al., 1973),
following NEMESIS scloud11wave.f.

The radiance field is expanded in azimuthal Fourier terms and discretised in zenith angle with the quadrature
points MU. For each Fourier term, each homogeneous layer is described by its reflection (R), transmission (T) and
source (J) matrices, obtained by doubling a thin initial layer, and the layers are then added from the bottom of
the atmosphere (or from the top, for upward-looking geometries).

Two methods are available for the thin initial layer (DoublingStartLayerEnum):

    PADE (default) :: (2,2) Pade approximation of the exact solution of a thin layer of optical depth
                      tau0 <= theta/||K||, with the thermal source of an isothermal layer J = (E - R - T)*B.
                      Accurate to ~1e-6 or better with theta = 0.5.
    FIRST_ORDER    :: single-scattering layer of optical depth tau*2**-NN, NN = INT(LOG2(tau)) + 16, as in NEMESIS
                      (double1.f). Its error is linear in the initial optical depth (~1e-4).

The phase matrices of the aerosol populations and of Rayleigh scattering are integrated in azimuth on the
quadrature grid and normalised with the method of Hansen (1971), as in NEMESIS hansen.f.

Differences with the previous version of this module. With FIRST_ORDER, the numerics are those of NEMESIS, which
differ from the previous archNEMESIS core in three places (so results change at the ~1e-4 level):
    - the initial layer uses IPOW0 = 16 and NN = INT(LOG2(TAU)) + IPOW0 (previously IPOW0 = 12);
    - (E - R R) is always inverted when adding layers (no approximation for small reflection anymore);
    - the Hansen normalisation factors are reset at the first Fourier term, and a phase matrix whose normalisation
      does not converge is left uncorrected.

Structure, and correspondence with the previous version (and the NEMESIS routines):

    scloud11wave_core            Entry point (same arguments as before, plus idouble, theta, nthreads); prepares the
                                 inputs and calls spectrum_wavelengths for groups of wavelengths in threads
    spectrum_wavelengths         Loop over wavelengths (previously the main loop of scloud11wave_core)
      phase_functions_wavelength  Phase functions on the scattering angle grid       (phasint2 / calc_pmat6)
      spectrum_row               Loop over Fourier terms and g-ordinates for one wavelength
        phase_matrices_fourier_term  Azimuthal integration and normalisation         (phasint2, hansen)
        layer_matrices           R, T, J of each layer for one Fourier term          (calc_rtj_matrix)
          scattering_layers      Layers with scattering, LANES at a time:
            initial_layer_pade / initial_layer_first_order                           (double1)
            double_layers        Doubling up to the optical depth of the layer       (double1)
          layer_non_scattering   Layers without scattering (transmission only)
        add_layer                Adding of the layers from the bottom                (addp / add)
        radiance_inside          Radiance at an interior level                       (idown / iup)
        angle_quadrature         Interpolation to the observation angles             (angle_quadrature)

The R, T and J matrices of LANES layers are calculated together with SIMD vector instructions (see "SIMD LANE
VECTORS" below). These are written with numba intrinsics (llvmlite), and only the functions in that section use
them: the rest of the module is plain numba. These bits are a little technical and frightening, but won't
need to be changed in future.
"""

from collections import namedtuple

import numpy as np
from numba import njit, types
from numba.core import cgutils
from numba.extending import intrinsic
from llvmlite import ir

from archnemesis.enum import DoublingStartLayerEnum

import archnemesis.cfg.logs as logging
_lgr = logging.getLogger(__name__)


IPOW0 = 16                    #Initial layer optical depth TAU*2**-(INT(LOG2(TAU))+IPOW0) for the first-order method (NEMESIS)
HANSEN_TOLERANCE = 1.0e-14    #Convergence of the Hansen normalisation
HANSEN_MAXITER = 10000        #Maximum number of iterations of the Hansen normalisation
FOURIER_TOLERANCE = 1.0e-5    #Convergence of the azimuthal Fourier expansion
PADE_THETA = 0.5              #Default maximum norm of the Pade initial layer (tau0*||K||)
IDOUBLE_FIRST_ORDER = int(DoublingStartLayerEnum.FIRST_ORDER)   #Values of idouble in the compiled functions
IDOUBLE_PADE = int(DoublingStartLayerEnum.PADE)

#Most functions take nmu_t, a tuple whose length is the number of quadrature points nmu. The length of a tuple is
#part of its type, so numba compiles these functions for each nmu with nmu = len(nmu_t) known at compile time, and
#the small matrix operations are compiled for that size. This is a bit of a dirty little trick, but it works nicely.


##############################################################################################################
##############################################################################################################
#                                         SMALL MATRIX OPERATIONS
##############################################################################################################
##############################################################################################################

@njit(fastmath=True, cache=True, inline='always')
def matmul_into(A, B, C, nmu_t):
    '''
    Matrix multiplication C = A @ B of nmu x nmu matrices (C must not be A or B)
    '''
    nmu = len(nmu_t)
    for i in range(nmu):
        for j in range(nmu):
            s = 0.0
            for k in range(nmu):
                s += A[i, k] * B[k, j]
            C[i, j] = s

@njit(fastmath=True, cache=True, inline='always')
def matvec_into(A, x, y, nmu_t):
    '''
    Matrix-vector multiplication y = A @ x (y must not be x)
    '''
    nmu = len(nmu_t)
    for i in range(nmu):
        s = 0.0
        for k in range(nmu):
            s += A[i, k] * x[k]
        y[i] = s

@njit(fastmath=True, cache=True)
def invert_into(A, Ainv, work, nmu_t):
    '''
    Inverse of an nmu x nmu matrix by Gauss-Jordan elimination with partial pivoting

    Inputs
    ______

    A(nmu,nmu) :: Matrix to invert (not modified)
    work(nmu,2*nmu) :: Work array

    Outputs
    _______

    Ainv(nmu,nmu) :: Inverse of A
    '''
    nmu = len(nmu_t)
    n = nmu
    for i in range(n):
        for j in range(n):
            work[i, j] = A[i, j]
            work[i, n+j] = 1.0 if i == j else 0.0

    for col in range(n):
        #Pivot: row with the largest element in this column
        piv = col
        amax = abs(work[col, col])
        for i in range(col+1, n):
            if abs(work[i, col]) > amax:
                amax = abs(work[i, col])
                piv = i
        if piv != col:
            for j in range(2*n):
                tmp = work[col, j]
                work[col, j] = work[piv, j]
                work[piv, j] = tmp
        #Normalising the pivot row and eliminating the column from the other rows
        p = 1.0 / work[col, col]
        for j in range(2*n):
            work[col, j] *= p
        for i in range(n):
            if i != col:
                f = work[i, col]
                if f != 0.0:
                    for j in range(2*n):
                        work[i, j] -= f * work[col, j]

    for i in range(n):
        for j in range(n):
            Ainv[i, j] = work[i, n+j]


#Work arrays of the layer calculations (nmu x nmu matrices unless stated). Containers are passed by value in numba,
#so they are kept small, and the innermost operations (doubling, adding) take their work arrays explicitly.
#   MatrixWork :: A, B, C, D (temporaries), v1, v2 (nmu), inv (nmu,2*nmu, matrix inversion)
MatrixWork = namedtuple('MatrixWork', ['A', 'B', 'C', 'D', 'v1', 'v2', 'inv'])

@njit(cache=True)
def allocate_matrix_work(nmu):
    return MatrixWork(np.zeros((nmu, nmu)), np.zeros((nmu, nmu)), np.zeros((nmu, nmu)), np.zeros((nmu, nmu)),
                      np.zeros(nmu), np.zeros(nmu), np.zeros((nmu, 2*nmu)))


##############################################################################################################
##############################################################################################################
#                                             PHASE MATRICES
##############################################################################################################
##############################################################################################################

@njit(fastmath=True, cache=True)
def scattering_angle_grid(mu, nphi):
    '''
    Cosine of the scattering angle between the quadrature directions for the azimuth integration

    Inputs
    ______

    mu(nmu) :: Quadrature points (cosine of the zenith angle)
    nphi :: Number of azimuth intervals (the azimuth grid has nphi+1 points from 0 to 2*pi)

    Outputs
    _______

    cpl(nmu,nmu,nphi+1) :: cos(alpha) for scattering between two downward (or two upward) directions
    cmi(nmu,nmu,nphi+1) :: cos(alpha) for scattering between a downward and an upward direction
    '''
    nmu = len(mu)
    dphi = 2.0 * np.pi / nphi
    cpl = np.zeros((nmu, nmu, nphi+1))
    cmi = np.zeros((nmu, nmu, nphi+1))
    for i in range(nmu):
        sthi = np.sqrt(1.0 - mu[i]*mu[i])
        for j in range(nmu):
            sthj = np.sqrt(1.0 - mu[j]*mu[j])
            for k in range(nphi+1):
                x = sthi * sthj * np.cos(k*dphi)
                cpl[i, j, k] = min(max(x + mu[i]*mu[j], -1.0), 1.0)
                cmi[i, j, k] = min(max(x - mu[i]*mu[j], -1.0), 1.0)
    return cpl, cmi

@njit(fastmath=True, cache=True)
def azimuth_weights(nf, nphi):
    '''
    Weights of the trapezoidal azimuth integration of each Fourier term of the phase function
    (including cos(ic*phi) and the normalisation 1/(2*pi) for ic=0 and 1/pi otherwise)

    Outputs
    _______

    w(nf+1,nphi+1) :: Weights
    '''
    dphi = 2.0 * np.pi / nphi
    w = np.zeros((nf+1, nphi+1))
    for ic in range(nf+1):
        for k in range(nphi+1):
            wk = dphi
            if k == 0 or k == nphi:
                wk = 0.5 * dphi
            if ic == 0:
                wk = wk / (2.0*np.pi)
            else:
                wk = wk / np.pi
            w[ic, k] = wk * np.cos(ic * k * dphi)
    return w

@njit(fastmath=True, cache=True)
def interpolation_brackets(xp, x):
    '''
    Brackets of the points x on the increasing grid xp, so that linear interpolation of any function tabulated
    on xp (as np.interp, constant beyond the end points) is fp[j] + (fp[j+1]-fp[j])/dxx*dx

    Inputs
    ______

    xp(nphas) :: Increasing grid
    x(nmu,nmu,nphi+1) :: Points at which to interpolate

    Outputs
    _______

    jx(nmu,nmu,nphi+1) :: Index of the left point (the end point if x is outside the grid, with dx = 0)
    dx(nmu,nmu,nphi+1) :: x - xp[jx] (0 if x is outside the grid)
    dxx(nmu,nmu,nphi+1) :: xp[jx+1] - xp[jx] (1 if x is outside the grid)
    '''
    n1, n2, n3 = x.shape
    nphas = len(xp)
    jx = np.zeros((n1, n2, n3), dtype=np.int64)
    dx = np.zeros((n1, n2, n3))
    dxx = np.ones((n1, n2, n3))
    for i in range(n1):
        for j in range(n2):
            for k in range(n3):
                v = x[i, j, k]
                if v <= xp[0]:
                    jx[i, j, k] = 0
                elif v >= xp[nphas-1]:
                    jx[i, j, k] = nphas - 1
                else:
                    jj = np.searchsorted(xp, v, side='right') - 1
                    jx[i, j, k] = jj
                    dx[i, j, k] = v - xp[jj]
                    dxx[i, j, k] = xp[jj+1] - xp[jj]
    return jx, dx, dxx

#The phase function on the scattering angle grid is symmetric in the two directions (i,j) and in the azimuth
#(phi -> 2*pi - phi): it is evaluated for i <= j and k <= nphi/2 and copied to the symmetric points.

@njit(fastmath=True, cache=True)
def phase_tabulated_on_grid(pfunc, jx, dx, dxx, out, nmu_t):
    '''
    Phase function tabulated as a function of cos(alpha), interpolated linearly at the points of the scattering
    angle grid (brackets from interpolation_brackets)

    Inputs
    ______

    pfunc(nphas) :: Phase function on the grid used to calculate the brackets
    jx, dx, dxx(nmu,nmu,nphi+1) :: Interpolation brackets

    Outputs
    _______

    out(nmu,nmu,nphi+1) :: Phase function at the grid points
    '''
    nmu = len(nmu_t)
    nphi = out.shape[2] - 1
    for i in range(nmu):
        for j in range(i, nmu):
            for k in range(nphi//2 + 1):
                jj = jx[i, j, k]
                if dx[i, j, k] == 0.0:
                    v = pfunc[jj]
                else:
                    v = pfunc[jj] + (pfunc[jj+1] - pfunc[jj]) / dxx[i, j, k] * dx[i, j, k]
                out[i, j, k] = v
                out[j, i, k] = v
                out[i, j, nphi-k] = v
                out[j, i, nphi-k] = v

@njit(fastmath=True, cache=True)
def phase_henyey_greenstein_on_grid(f, g1, g2, calpha, out, nmu_t):
    '''
    Double Henyey-Greenstein phase function (normalised to 1 over the sphere) at the points of the scattering
    angle grid

    Inputs
    ______

    f :: Fraction of the first Henyey-Greenstein function
    g1, g2 :: Asymmetry parameters of the two Henyey-Greenstein functions
    calpha(nmu,nmu,nphi+1) :: Cosine of the scattering angle

    Outputs
    _______

    out(nmu,nmu,nphi+1) :: Phase function at the grid points
    '''
    nmu = len(nmu_t)
    nphi = out.shape[2] - 1
    hg11 = 1.0 - g1*g1
    hg12 = 2.0 - hg11
    hg21 = 1.0 - g2*g2
    hg22 = 2.0 - hg21
    for i in range(nmu):
        for j in range(i, nmu):
            for k in range(nphi//2 + 1):
                x = calpha[i, j, k]
                v = (f * hg11 / np.sqrt(hg12 - 2.0*g1*x)**3
                     + (1.0-f) * hg21 / np.sqrt(hg22 - 2.0*g2*x)**3) / (4.0*np.pi)
                out[i, j, k] = v
                out[j, i, k] = v
                out[i, j, nphi-k] = v
                out[j, i, nphi-k] = v

@njit(fastmath=True, cache=True)
def phase_rayleigh_on_grid(calpha, out, nmu_t):
    '''
    Rayleigh scattering phase function (normalised to 1 over the sphere) at the points of the scattering angle grid
    '''
    nmu = len(nmu_t)
    nphi = out.shape[2] - 1
    for i in range(nmu):
        for j in range(nmu):
            for k in range(nphi+1):
                x = calpha[i, j, k]
                out[i, j, k] = 0.75 * (1.0 + x*x) / (4.0*np.pi)

@njit(fastmath=True, cache=True)
def fourier_phase_matrices(ppl_grid, pmi_grid, w, ppl, pmi, nmu_t):
    '''
    Azimuthally-integrated phase matrices of one Fourier term

    Inputs
    ______

    ppl_grid, pmi_grid(nmu,nmu,nphi+1) :: Phase function at cpl and cmi (scattering_angle_grid)
    w(nphi+1) :: Azimuth weights of this Fourier term (azimuth_weights)

    Outputs
    _______

    ppl(nmu,nmu) :: Phase matrix for scattering between two downward (or two upward) directions
    pmi(nmu,nmu) :: Phase matrix for scattering between a downward and an upward direction
    '''
    nmu = len(nmu_t)
    npt = len(w)
    for i in range(nmu):
        for j in range(nmu):
            spl = 0.0
            smi = 0.0
            for k in range(npt):
                spl += w[k] * ppl_grid[i, j, k]
                smi += w[k] * pmi_grid[i, j, k]
            ppl[i, j] = spl
            pmi[i, j] = smi

@njit(fastmath=True, cache=True)
def hansen_normalisation(ic, ppl, pmi, wtmu, fc, rsum, tsum, nmu_t):
    '''
    Normalise the phase matrices with the method of Hansen (1971, J. Atmos. Sci., 28, 1400), as NEMESIS hansen.f.

    The normalisation of the true phase function is: integral over sphere [ P(mu,mu',phi) * dO] = 1. For ic=0,
    the symmetric correction factors fc are found iteratively (starting from 1) so that each column of the
    corrected phase matrices integrates to 1. The factors are applied to ppl for all Fourier terms. If the
    iteration does not converge, ppl is left uncorrected for ic=0 (as in NEMESIS, the partly iterated factors
    are still applied for ic>0).

    Inputs
    ______

    ic :: Fourier term
    ppl(nmu,nmu), pmi(nmu,nmu) :: Phase matrices (ppl is corrected in place)
    wtmu(nmu) :: Quadrature weights
    fc(nmu,nmu) :: Correction factors (calculated for ic=0, used for ic>0)
    rsum, tsum(nmu) :: Work arrays

    Outputs
    _______

    converged :: False if the normalisation did not converge
    '''
    nmu = len(nmu_t)
    x1 = 2.0 * np.pi
    if ic == 0:
        for j in range(nmu):
            s = 0.0
            for i in range(nmu):
                s += pmi[i, j] * wtmu[i]
            rsum[j] = s * x1
        for i in range(nmu):
            for j in range(nmu):
                fc[i, j] = 1.0
        converged = False
        for niter in range(HANSEN_MAXITER):
            test = 0.0
            for j in range(nmu):
                s = 0.0
                for i in range(nmu):
                    s += ppl[i, j] * wtmu[i] * fc[i, j]
                tsum[j] = s * x1
                test = max(test, abs(rsum[j] + tsum[j] - 1.0))
            if test < HANSEN_TOLERANCE:
                converged = True
                break
            for j in range(nmu):
                xj = (1.0 - rsum[j]) / tsum[j]
                for i in range(j+1):
                    xi = (1.0 - rsum[i]) / tsum[i]
                    fc[i, j] = 0.5 * (fc[i, j] * xj + fc[j, i] * xi)
                    fc[j, i] = fc[i, j]
        if not converged:
            return False
    for i in range(nmu):
        for j in range(nmu):
            ppl[i, j] *= fc[i, j]
    return True


#Phase matrices of the aerosol populations at one wavelength. The phase functions on the scattering angle grid
#are evaluated once per wavelength, and the Fourier terms are calculated when first needed (nterms terms so far).
#   ppl_grid, pmi_grid (ncont,nmu,nmu,nphi+1) :: phase functions on the scattering angle grid
#   PPL, PMI (ncont,nf+1,nmu,nmu) :: normalised phase matrices of each Fourier term
#   fc (ncont,nmu,nmu) :: Hansen correction factors; rsum, tsum (nmu) :: work arrays
#   nterms (1) :: number of Fourier terms calculated; nfail (1) :: Hansen normalisations that did not converge
PhaseWork = namedtuple('PhaseWork', ['ppl_grid', 'pmi_grid', 'PPL', 'PMI', 'fc', 'rsum', 'tsum', 'nterms', 'nfail'])

@njit(cache=True)
def allocate_phase_work(ncont, nmu, nf, nphi):
    return PhaseWork(np.zeros((ncont, nmu, nmu, nphi+1)), np.zeros((ncont, nmu, nmu, nphi+1)),
                     np.zeros((ncont, nf+1, nmu, nmu)), np.zeros((ncont, nf+1, nmu, nmu)),
                     np.ones((ncont, nmu, nmu)), np.zeros(nmu), np.zeros(nmu),
                     np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64))

@njit(fastmath=True, cache=True)
def phase_functions_wavelength(iwave, phasarr, imie, shared_grid, jx, dx, dxx, cpl, cmi, pw, nmu_t):
    '''
    Phase functions of all aerosol populations at one wavelength on the scattering angle grid

    Inputs
    ______

    iwave :: Wavelength index
    phasarr(ncont,nwave,2,nphas) :: Phase functions (imie=1: tabulated on increasing cos(theta), phasarr[:,:,1,:];
                                    imie=0: double Henyey-Greenstein parameters f,g1,g2 in phasarr[:,:,0,0:3])
    imie :: 0 for double Henyey-Greenstein, otherwise tabulated phase functions
    shared_grid :: True if all tabulated phase functions use the same cos(theta) grid (brackets jx,dx,dxx)
    cpl, cmi(nmu,nmu,nphi+1) :: Scattering angle grid

    Outputs
    _______

    pw :: Phase work arrays (ppl_grid and pmi_grid filled, no Fourier terms calculated yet)
    '''
    nmu = len(nmu_t)
    ncont = phasarr.shape[0]
    for icont in range(ncont):
        if imie == 0:
            f = phasarr[icont, iwave, 0, 0]
            g1 = phasarr[icont, iwave, 0, 1]
            g2 = phasarr[icont, iwave, 0, 2]
            phase_henyey_greenstein_on_grid(f, g1, g2, cpl, pw.ppl_grid[icont], nmu_t)
            phase_henyey_greenstein_on_grid(f, g1, g2, cmi, pw.pmi_grid[icont], nmu_t)
        else:
            pfunc = phasarr[icont, iwave, 0, :]
            if shared_grid:
                phase_tabulated_on_grid(pfunc, jx[0], dx[0], dxx[0], pw.ppl_grid[icont], nmu_t)
                phase_tabulated_on_grid(pfunc, jx[1], dx[1], dxx[1], pw.pmi_grid[icont], nmu_t)
            else:
                xmu = phasarr[icont, iwave, 1, :].copy()
                j1, d1, dd1 = interpolation_brackets(xmu, cpl)
                phase_tabulated_on_grid(pfunc, j1, d1, dd1, pw.ppl_grid[icont], nmu_t)
                j1, d1, dd1 = interpolation_brackets(xmu, cmi)
                phase_tabulated_on_grid(pfunc, j1, d1, dd1, pw.pmi_grid[icont], nmu_t)
    pw.nterms[0] = 0

@njit(fastmath=True, cache=True)
def phase_matrices_fourier_term(ic, wphi, wtmu, pw, nmu_t):
    '''
    Normalised phase matrices of all aerosol populations for Fourier term ic (terms are calculated in order)
    '''
    nmu = len(nmu_t)
    ncont = pw.PPL.shape[0]
    for icont in range(ncont):
        fourier_phase_matrices(pw.ppl_grid[icont], pw.pmi_grid[icont], wphi[ic], pw.PPL[icont, ic],
                               pw.PMI[icont, ic], nmu_t)
        if not hansen_normalisation(ic, pw.PPL[icont, ic], pw.PMI[icont, ic], wtmu, pw.fc[icont],
                                    pw.rsum, pw.tsum, nmu_t):
            pw.nfail[0] += 1
    pw.nterms[0] = ic + 1

@njit(fastmath=True, cache=True)
def rayleigh_phase_matrices(cpl, cmi, wtmu, wphi, nmu_t):
    '''
    Normalised Rayleigh scattering phase matrices for all Fourier terms (independent of wavelength)

    Outputs
    _______

    PPLR, PMIR(nf+1,nmu,nmu) :: Phase matrices
    nfail :: Number of Hansen normalisations that did not converge
    '''
    nmu = len(nmu_t)
    nf = wphi.shape[0] - 1
    nphi = wphi.shape[1] - 1
    ppl_grid = np.zeros((nmu, nmu, nphi+1))
    pmi_grid = np.zeros((nmu, nmu, nphi+1))
    phase_rayleigh_on_grid(cpl, ppl_grid, nmu_t)
    phase_rayleigh_on_grid(cmi, pmi_grid, nmu_t)
    PPLR = np.zeros((nf+1, nmu, nmu))
    PMIR = np.zeros((nf+1, nmu, nmu))
    fc = np.ones((nmu, nmu))
    rsum = np.zeros(nmu)
    tsum = np.zeros(nmu)
    nfail = 0
    for ic in range(nf+1):
        fourier_phase_matrices(ppl_grid, pmi_grid, wphi[ic], PPLR[ic], PMIR[ic], nmu_t)
        if not hansen_normalisation(ic, PPLR[ic], PMIR[ic], wtmu, fc, rsum, tsum, nmu_t):
            nfail += 1
    return PPLR, PMIR, nfail


##############################################################################################################
##############################################################################################################
#                                           SIMD LANE VECTORS
##############################################################################################################
##############################################################################################################

#The R, T and J matrices of the homogeneous layers are calculated for LANES layers at once. Their matrices are
#stored with the layer as the last (contiguous) axis, e.g. (nmu,nmu,LANES), and the operations below act on the
#LANES values of one matrix element at a time as a "lane vector". Lane vectors are tuples of float64 in numba, but
#the functions here (numba intrinsics) load, combine and store them as LLVM vectors, so that the arithmetic of
#all layers is done together in the SIMD registers of the CPU. The number of lanes is the length of the tuple
#lane_t (a compile-time constant).

LANES = 8      #Number of layers calculated together

def _lane_vector_type(L):
    return ir.VectorType(ir.DoubleType(), L)

def _tuple_to_vector(builder, tup, L):
    vec = ir.Constant(_lane_vector_type(L), ir.Undefined)
    for l in range(L):
        vec = builder.insert_element(vec, builder.extract_value(tup, l), ir.Constant(ir.IntType(32), l))
    return vec

def _vector_to_tuple(builder, tupty, vec, L):
    tup = cgutils.get_null_value(tupty)
    for l in range(L):
        tup = builder.insert_value(tup, builder.extract_element(vec, ir.Constant(ir.IntType(32), l)), l)
    return tup

def _lane_pointer(context, builder, aryty, ary, indices, L):
    #Pointer to the LANES consecutive elements arr[indices..., 0:L] as an LLVM vector pointer
    ary = context.make_array(aryty)(context, builder, ary)
    idx = list(indices) + [context.get_constant(types.intp, 0)]
    ptr = cgutils.get_item_pointer(context, builder, aryty, ary, idx)
    return builder.bitcast(ptr, ir.PointerType(_lane_vector_type(L)))

@intrinsic
def lane_zero(typingctx, lane_t):
    '''Lane vector of zeros'''
    L = len(lane_t)
    ret = types.UniTuple(types.float64, L)
    def codegen(context, builder, sig, args):
        return cgutils.get_null_value(context.get_value_type(ret))
    return ret(lane_t), codegen

@intrinsic
def lane_splat(typingctx, x, lane_t):
    '''Lane vector with the scalar x in all lanes'''
    L = len(lane_t)
    ret = types.UniTuple(types.float64, L)
    def codegen(context, builder, sig, args):
        val = context.cast(builder, args[0], sig.args[0], types.float64)
        tup = cgutils.get_null_value(context.get_value_type(ret))
        for l in range(L):
            tup = builder.insert_value(tup, val, l)
        return tup
    return ret(x, lane_t), codegen

@intrinsic
def lane_load(typingctx, arr, i, j, lane_t):
    '''Lanes arr[i,j,:] of an array with the lane axis last (3 dimensions)'''
    L = len(lane_t)
    ret = types.UniTuple(types.float64, L)
    def codegen(context, builder, sig, args):
        vptr = _lane_pointer(context, builder, sig.args[0], args[0], args[1:3], L)
        return _vector_to_tuple(builder, context.get_value_type(ret), builder.load(vptr, align=8), L)
    return ret(arr, i, j, lane_t), codegen

@intrinsic
def lane_store(typingctx, arr, i, j, x):
    '''Store a lane vector in arr[i,j,:] (3 dimensions, lane axis last)'''
    L = len(x)
    def codegen(context, builder, sig, args):
        vptr = _lane_pointer(context, builder, sig.args[0], args[0], args[1:3], L)
        builder.store(_tuple_to_vector(builder, args[3], L), vptr, align=8)
        return context.get_dummy_value()
    return types.none(arr, i, j, x), codegen

@intrinsic
def lane_load1(typingctx, arr, i, lane_t):
    '''Lanes arr[i,:] of an array with the lane axis last (2 dimensions)'''
    L = len(lane_t)
    ret = types.UniTuple(types.float64, L)
    def codegen(context, builder, sig, args):
        vptr = _lane_pointer(context, builder, sig.args[0], args[0], args[1:2], L)
        return _vector_to_tuple(builder, context.get_value_type(ret), builder.load(vptr, align=8), L)
    return ret(arr, i, lane_t), codegen

@intrinsic
def lane_store1(typingctx, arr, i, x):
    '''Store a lane vector in arr[i,:] (2 dimensions, lane axis last)'''
    L = len(x)
    def codegen(context, builder, sig, args):
        vptr = _lane_pointer(context, builder, sig.args[0], args[0], args[1:2], L)
        builder.store(_tuple_to_vector(builder, args[2], L), vptr, align=8)
        return context.get_dummy_value()
    return types.none(arr, i, x), codegen

@intrinsic
def lane_load0(typingctx, arr, lane_t):
    '''Lanes arr[:] of a 1-dimensional array of length LANES'''
    L = len(lane_t)
    ret = types.UniTuple(types.float64, L)
    def codegen(context, builder, sig, args):
        vptr = _lane_pointer(context, builder, sig.args[0], args[0], [], L)
        return _vector_to_tuple(builder, context.get_value_type(ret), builder.load(vptr, align=8), L)
    return ret(arr, lane_t), codegen

def _lane_binary(name, op):
    #Intrinsic applying the LLVM instruction op (e.g. 'fadd') lane by lane to two lane vectors
    def typer(typingctx, a, b):
        L = len(a)
        def codegen(context, builder, sig, args):
            va = _tuple_to_vector(builder, args[0], L)
            vb = _tuple_to_vector(builder, args[1], L)
            res = getattr(builder, op)(va, vb, flags=('fast',))
            return _vector_to_tuple(builder, context.get_value_type(sig.return_type), res, L)
        return a(a, b), codegen
    typer.__name__ = name
    return intrinsic(typer)

lane_add = _lane_binary('lane_add', 'fadd')    #a + b lane by lane
lane_sub = _lane_binary('lane_sub', 'fsub')    #a - b lane by lane
lane_mul = _lane_binary('lane_mul', 'fmul')    #a * b lane by lane
lane_div = _lane_binary('lane_div', 'fdiv')    #a / b lane by lane

@intrinsic
def lane_fma(typingctx, a, b, c):
    '''a * b + c lane by lane'''
    L = len(a)
    def codegen(context, builder, sig, args):
        va, vb, vc = (_tuple_to_vector(builder, x, L) for x in args)
        r = builder.fadd(builder.fmul(va, vb, flags=('fast',)), vc, flags=('fast',))
        return _vector_to_tuple(builder, context.get_value_type(sig.return_type), r, L)
    return a(a, b, c), codegen

@intrinsic
def lane_where(typingctx, mask, a, b):
    '''a in the lanes where mask is non-zero, b in the others'''
    L = len(a)
    def codegen(context, builder, sig, args):
        vm, va, vb = (_tuple_to_vector(builder, x, L) for x in args)
        cond = builder.fcmp_unordered('!=', vm, ir.Constant(_lane_vector_type(L), [0.0]*L))
        return _vector_to_tuple(builder, context.get_value_type(sig.return_type), builder.select(cond, va, vb), L)
    return a(mask, a, b), codegen


@njit(fastmath=True, cache=True)
def matmul_lanes(A, B, C, nmu_t, lane_t):
    '''
    C = A @ B for the LANES matrices of (nmu,nmu,LANES) arrays (C must not be A or B)
    '''
    nmu = len(nmu_t)
    for i in range(nmu):
        for j in range(nmu):
            acc = lane_zero(lane_t)
            for k in range(nmu):
                acc = lane_fma(lane_load(A, i, k, lane_t), lane_load(B, k, j, lane_t), acc)
            lane_store(C, i, j, acc)

@njit(fastmath=True, cache=True)
def matvec_lanes(A, x, y, nmu_t, lane_t):
    '''
    y = A @ x for (nmu,nmu,LANES) matrices and (nmu,LANES) vectors (y must not be x)
    '''
    nmu = len(nmu_t)
    for i in range(nmu):
        acc = lane_zero(lane_t)
        for k in range(nmu):
            acc = lane_fma(lane_load(A, i, k, lane_t), lane_load1(x, k, lane_t), acc)
        lane_store1(y, i, acc)

@njit(fastmath=True, cache=True)
def invert_lanes(A, Ainv, work, nmu_t, lane_t):
    '''
    Inverse of the LANES matrices of an (nmu,nmu,LANES) array by Gauss-Jordan elimination without pivoting.
    Used for the matrices of the doubling and of the Pade initial layer, which are close to the identity
    (E - R R with ||R|| < 1, and I + O(theta^2) for the Pade layer).

    Inputs
    ______

    A(nmu,nmu,LANES) :: Matrices to invert (not modified)
    work(nmu,2*nmu,LANES) :: Work array

    Outputs
    _______

    Ainv(nmu,nmu,LANES) :: Inverses
    '''
    nmu = len(nmu_t)
    one = lane_splat(1.0, lane_t)
    zero = lane_zero(lane_t)
    for i in range(nmu):
        for j in range(nmu):
            lane_store(work, i, j, lane_load(A, i, j, lane_t))
            lane_store(work, i, nmu+j, one if i == j else zero)
    for col in range(nmu):
        p = lane_div(one, lane_load(work, col, col, lane_t))
        for j in range(2*nmu):
            lane_store(work, col, j, lane_mul(lane_load(work, col, j, lane_t), p))
        for i in range(nmu):
            if i != col:
                f = lane_load(work, i, col, lane_t)
                for j in range(2*nmu):
                    lane_store(work, i, j, lane_sub(lane_load(work, i, j, lane_t),
                                                    lane_mul(f, lane_load(work, col, j, lane_t))))
    for i in range(nmu):
        for j in range(nmu):
            lane_store(Ainv, i, j, lane_load(work, i, nmu+j, lane_t))


##############################################################################################################
##############################################################################################################
#                                  HOMOGENEOUS LAYERS: INITIAL LAYER AND DOUBLING
##############################################################################################################
##############################################################################################################

@njit(fastmath=True, cache=True)
def gamma_matrices(ic, mu, wtmu, pplpl, pplmi, omega, gpp, gpm, nmu_t):
    '''
    Matrices Gamma++ and Gamma+- of the radiative transfer equation of a homogeneous layer (Plass et al., 1973)

        Gamma++ = M^-1 (E - c P++ W),   Gamma+- = M^-1 c P+- W,   c = omega*pi*(1 + delta_ic0)

    where M = diag(mu) and W = diag(wtmu)
    '''
    nmu = len(nmu_t)
    con = omega * np.pi
    if ic == 0:
        con *= 2.0
    for i in range(nmu):
        for j in range(nmu):
            e = 1.0 if i == j else 0.0
            gpp[i, j] = (e - pplpl[i, j] * wtmu[j] * con) / mu[i]
            gpm[i, j] = pplmi[i, j] * wtmu[j] * con / mu[i]

@njit(fastmath=True, cache=True)
def doublings_first_order(taut):
    '''
    Number of doublings NN = INT(LOG(taut)/LOG(2)) + IPOW0 and initial optical depth tau0 = taut*2**-NN (tau0 = taut
    if NN < 1) of the first-order initial layer, as NEMESIS double1.f
    '''
    nn = int(np.log(taut) / np.log(2.0)) + IPOW0
    if nn >= 1:
        return nn, taut / (2.0**nn)
    return 0, taut

@njit(fastmath=True, cache=True)
def doublings_pade(taut, gpp, gpm, theta, nmu_t):
    '''
    Number of doublings NN and initial optical depth tau0 = taut*2**-NN of the Pade initial layer: the smallest NN
    such that tau0*||K|| <= theta, with ||K|| the maximum absolute row sum of K = [[Gamma++, -Gamma+-],
    [Gamma+-, -Gamma++]]
    '''
    nmu = len(nmu_t)
    knorm = 0.0
    for a in range(nmu):
        s = 0.0
        for b in range(nmu):
            s += abs(gpp[a, b]) + abs(gpm[a, b])
        knorm = max(knorm, s)
    nn = 0
    tau0 = taut
    while tau0 * knorm > theta:
        tau0 *= 0.5
        nn += 1
    return nn, tau0

@njit(fastmath=True, cache=True)
def initial_layer_first_order(ic, mu, tau0, omega, bc, gpp, gpm, r, t, j, nmu_t, lane_t):
    '''
    Single-scattering initial layers (as NEMESIS double1.f), for LANES layers

        T0 = E - tau0 Gamma++,   R0 = tau0 Gamma+-,   J0 = (1 - omega) B tau0 / mu   (ic = 0)

    Inputs
    ______

    ic :: Fourier term
    mu(nmu) :: Quadrature points
    tau0, omega, bc(LANES) :: Initial optical depth, single scattering albedo and Planck function of each layer
    gpp, gpm(nmu,nmu,LANES) :: Gamma++ and Gamma+- of each layer

    Outputs
    _______

    r, t(nmu,nmu,LANES), j(nmu,LANES) :: R, T, J of the initial layers
    '''
    nmu = len(nmu_t)
    tau0v = lane_load0(tau0, lane_t)
    jfac = lane_mul(lane_mul(lane_sub(lane_splat(1.0, lane_t), lane_load0(omega, lane_t)), lane_load0(bc, lane_t)), tau0v)
    for a in range(nmu):
        for b in range(nmu):
            e = lane_splat(1.0 if a == b else 0.0, lane_t)
            lane_store(t, a, b, lane_sub(e, lane_mul(tau0v, lane_load(gpp, a, b, lane_t))))
            lane_store(r, a, b, lane_mul(tau0v, lane_load(gpm, a, b, lane_t)))
        if ic == 0:
            lane_store1(j, a, lane_mul(jfac, lane_splat(1.0 / mu[a], lane_t)))
        else:
            lane_store1(j, a, lane_zero(lane_t))

@njit(fastmath=True, cache=True)
def initial_layer_pade(tau0, gpp, gpm, r, t, P, A, B, C, D, work, nmu_t, lane_t):
    '''
    Pade initial layers, for LANES layers.

    For a layer of optical depth tau, the radiance field obeys d/dtau [I+; I-] = -K [I+; I-] with
    K = [[Gamma++, -Gamma+-], [Gamma+-, -Gamma++]]. The propagator of the initial layer Phi = expm(-tau0*K) is
    approximated by the (2,2) Pade approximant D^-1 N, with N, D = I -+ X/2 + X^2/12 and X = -tau0*K, and

        R0 = -Phi22^-1 Phi21,   T0 = Phi11 + Phi12 R0

    The algebra is done in nmu x nmu blocks: in the basis S = [[I, I], [I, -I]], X becomes [[0, E], [F, 0]] with
    E = -tau0 (Gamma++ + Gamma+-) and F = -tau0 (Gamma++ - Gamma+-), so D^-1 needs two nmu x nmu inverses
    (Schur complement).

    Inputs
    ______

    tau0(LANES) :: Initial optical depth of each layer
    gpp, gpm(nmu,nmu,LANES) :: Gamma++ and Gamma+- of each layer
    P(16,nmu,nmu,LANES), A, B, C, D(nmu,nmu,LANES), work(nmu,2*nmu,LANES) :: Work arrays

    Outputs
    _______

    r, t(nmu,nmu,LANES) :: R, T of the initial layers
    On return, P[0:12] holds E, F, D11, D22, D11^-1, D11^-1 E, F D11^-1, S, S^-1, G11, G12, G21 and P[12] holds
    Phi22^-1; A, B, C, D hold Phi11, Phi12, Phi21, Phi22 (used for the derivatives)
    '''
    nmu = len(nmu_t)
    E, F, D11, D22, D11inv, AE, FA, S = P[0], P[1], P[2], P[3], P[4], P[5], P[6], P[7]
    Sinv, G11, G12, G21, P11, P12, P21, P22 = P[8], P[9], P[10], P[11], P[12], P[13], P[14], P[15]
    tau0v = lane_load0(tau0, lane_t)
    half = lane_splat(0.5, lane_t)
    twelfth = lane_splat(1.0 / 12.0, lane_t)
    quarter = lane_splat(0.25, lane_t)

    #Blocks of X in the basis S
    for a in range(nmu):
        for b in range(nmu):
            g1 = lane_load(gpp, a, b, lane_t)
            g2 = lane_load(gpm, a, b, lane_t)
            lane_store(E, a, b, lane_mul(lane_splat(-1.0, lane_t), lane_mul(tau0v, lane_add(g1, g2))))
            lane_store(F, a, b, lane_mul(tau0v, lane_sub(g2, g1)))

    #D = [[I + E F/12, -E/2], [-F/2, I + F E/12]], and D^-1 = [[G11, G12], [G21, S^-1]] with the Schur complement
    #S = (I + F E/12) - (F/2) (I + E F/12)^-1 (E/2)
    matmul_lanes(E, F, D11, nmu_t, lane_t)
    matmul_lanes(F, E, D22, nmu_t, lane_t)
    for a in range(nmu):
        for b in range(nmu):
            e = lane_splat(1.0 if a == b else 0.0, lane_t)
            lane_store(D11, a, b, lane_fma(lane_load(D11, a, b, lane_t), twelfth, e))
            lane_store(D22, a, b, lane_fma(lane_load(D22, a, b, lane_t), twelfth, e))
    invert_lanes(D11, D11inv, work, nmu_t, lane_t)
    matmul_lanes(D11inv, E, AE, nmu_t, lane_t)              #AE = D11^-1 E
    matmul_lanes(F, D11inv, FA, nmu_t, lane_t)              #FA = F D11^-1
    matmul_lanes(F, AE, S, nmu_t, lane_t)
    for a in range(nmu):
        for b in range(nmu):
            lane_store(S, a, b, lane_sub(lane_load(D22, a, b, lane_t), lane_mul(quarter, lane_load(S, a, b, lane_t))))
    invert_lanes(S, Sinv, work, nmu_t, lane_t)
    matmul_lanes(AE, Sinv, G12, nmu_t, lane_t)              #2 G12 = D11^-1 E S^-1
    matmul_lanes(Sinv, FA, G21, nmu_t, lane_t)              #2 G21 = S^-1 F D11^-1
    for a in range(nmu):
        for b in range(nmu):
            lane_store(G12, a, b, lane_mul(half, lane_load(G12, a, b, lane_t)))
            lane_store(G21, a, b, lane_mul(half, lane_load(G21, a, b, lane_t)))
    matmul_lanes(G12, FA, G11, nmu_t, lane_t)               #G11 = D11^-1 + G12 (F/2) D11^-1
    for a in range(nmu):
        for b in range(nmu):
            lane_store(G11, a, b, lane_fma(half, lane_load(G11, a, b, lane_t), lane_load(D11inv, a, b, lane_t)))

    #Psi = D^-1 N = I + D^-1 X  (X = [[0, E], [F, 0]] in the basis S)
    matmul_lanes(G12, F, P11, nmu_t, lane_t)
    matmul_lanes(G11, E, P12, nmu_t, lane_t)
    matmul_lanes(Sinv, F, P21, nmu_t, lane_t)
    matmul_lanes(G21, E, P22, nmu_t, lane_t)

    #Back to the original basis: Phi = S^-1 Psi S (Phi11 -> A, Phi12 -> B, Phi21 -> C, Phi22 -> D)
    for a in range(nmu):
        for b in range(nmu):
            e = lane_splat(1.0 if a == b else 0.0, lane_t)
            p11 = lane_add(lane_load(P11, a, b, lane_t), e)
            p12 = lane_load(P12, a, b, lane_t)
            p21 = lane_load(P21, a, b, lane_t)
            p22 = lane_add(lane_load(P22, a, b, lane_t), e)
            lane_store(A, a, b, lane_mul(half, lane_add(lane_add(p11, p12), lane_add(p21, p22))))
            lane_store(B, a, b, lane_mul(half, lane_sub(lane_add(p11, p21), lane_add(p12, p22))))
            lane_store(C, a, b, lane_mul(half, lane_sub(lane_add(p11, p12), lane_add(p21, p22))))
            lane_store(D, a, b, lane_mul(half, lane_sub(lane_add(p11, p22), lane_add(p12, p21))))

    #R0 = -Phi22^-1 Phi21, T0 = Phi11 + Phi12 R0 (Phi22^-1 in P[12], so that E, F, ..., G21 and Phi11, Phi12, Phi21
    #are kept for the derivatives)
    H = P[12]
    X = P[13]
    invert_lanes(D, H, work, nmu_t, lane_t)
    matmul_lanes(H, C, X, nmu_t, lane_t)
    for a in range(nmu):
        for b in range(nmu):
            lane_store(r, a, b, lane_mul(lane_splat(-1.0, lane_t), lane_load(X, a, b, lane_t)))
    matmul_lanes(B, r, X, nmu_t, lane_t)
    for a in range(nmu):
        for b in range(nmu):
            lane_store(t, a, b, lane_add(lane_load(A, a, b, lane_t), lane_load(X, a, b, lane_t)))

@njit(fastmath=True, cache=True)
def double_layers(ic, mask, r, t, j, A, B, C, D, work, v1, v2, nmu_t, lane_t):
    '''
    Add each of LANES homogeneous layers to itself (one doubling step, as NEMESIS add.f), in the lanes where mask
    is non-zero (the others are left unchanged)

        A = (E - R R)^-1,   R' = R + T A R T,   T' = T A T,   J' = T A (R J + J) + J   (J only for ic = 0)

    Inputs
    ______

    ic :: Fourier term
    mask(LANES) :: Non-zero for the layers to double
    r, t(nmu,nmu,LANES), j(nmu,LANES) :: R, T, J of the layers (updated in place)
    A, B, C, D(nmu,nmu,LANES), work(nmu,2*nmu,LANES), v1, v2(nmu,LANES) :: Work arrays
    '''
    nmu = len(nmu_t)
    m = lane_load0(mask, lane_t)
    matmul_lanes(r, r, C, nmu_t, lane_t)
    for a in range(nmu):
        for b in range(nmu):
            e = lane_splat(1.0 if a == b else 0.0, lane_t)
            lane_store(C, a, b, lane_sub(e, lane_load(C, a, b, lane_t)))
    invert_lanes(C, A, work, nmu_t, lane_t)
    matmul_lanes(t, A, B, nmu_t, lane_t)                    #B = T A
    matmul_lanes(B, r, C, nmu_t, lane_t)
    matmul_lanes(C, t, D, nmu_t, lane_t)                    #D = T A R T
    if ic == 0:
        matvec_lanes(r, j, v1, nmu_t, lane_t)
        for a in range(nmu):
            lane_store1(v1, a, lane_add(lane_load1(v1, a, lane_t), lane_load1(j, a, lane_t)))
        matvec_lanes(B, v1, v2, nmu_t, lane_t)
        for a in range(nmu):
            ja = lane_load1(j, a, lane_t)
            lane_store1(j, a, lane_where(m, lane_add(ja, lane_load1(v2, a, lane_t)), ja))
    matmul_lanes(B, t, C, nmu_t, lane_t)                    #C = T A T
    for a in range(nmu):
        for b in range(nmu):
            rab = lane_load(r, a, b, lane_t)
            lane_store(r, a, b, lane_where(m, lane_add(rab, lane_load(D, a, b, lane_t)), rab))
            lane_store(t, a, b, lane_where(m, lane_load(C, a, b, lane_t), lane_load(t, a, b, lane_t)))

@njit(fastmath=True, cache=True)
def layer_non_scattering(mu, taut, bc, r, t, j, nmu_t):
    '''
    R, T and J of a homogeneous absorbing (non-scattering) layer: T = diag(exp(-taut/mu)), R = 0, J = B (1 - T)
    '''
    nmu = len(nmu_t)
    for a in range(nmu):
        for b in range(nmu):
            r[a, b] = 0.0
            t[a, b] = 0.0
        tex = -taut / mu[a]
        if tex > -200.0:
            t[a, a] = np.exp(tex)
        else:
            t[a, a] = 0.0
        j[a] = bc * (1.0 - t[a, a])


#Work arrays of the LANES layers calculated together (lane axis last)
#   r, t (nmu,nmu,LANES), j (nmu,LANES) :: R, T, J;  gpp, gpm (nmu,nmu,LANES) :: Gamma++ and Gamma+-
#   tau0, omega, bc, mask (LANES) :: initial optical depth, single scattering albedo, Planck function, doubling mask
#   A, B, C, D (nmu,nmu,LANES), work (nmu,2*nmu,LANES), v1, v2 (nmu,LANES) :: temporaries
#   P (16,nmu,nmu,LANES) :: Pade initial layer
LaneWork = namedtuple('LaneWork', ['r', 't', 'j', 'gpp', 'gpm', 'tau0', 'omega', 'bc', 'mask',
                                   'A', 'B', 'C', 'D', 'work', 'v1', 'v2', 'P'])

@njit(cache=True)
def allocate_lane_work(nmu, L):
    return LaneWork(np.zeros((nmu, nmu, L)), np.zeros((nmu, nmu, L)), np.zeros((nmu, L)),
                    np.zeros((nmu, nmu, L)), np.zeros((nmu, nmu, L)),
                    np.zeros(L), np.zeros(L), np.zeros(L), np.zeros(L),
                    np.zeros((nmu, nmu, L)), np.zeros((nmu, nmu, L)), np.zeros((nmu, nmu, L)), np.zeros((nmu, nmu, L)),
                    np.zeros((nmu, 2*nmu, L)), np.zeros((nmu, L)), np.zeros((nmu, L)), np.zeros((16, nmu, nmu, L)))

@njit(fastmath=True, cache=True)
def scattering_layers(ic, idouble, mu, order, nscat, NN, TAU0, OMEGA, BC, GPP, GPM, RL, TL, JL, lw, nmu_t, lane_t):
    '''
    R, T and J of the scattering layers, LANES layers at a time: initial layer (Pade or first-order) and NN
    doublings. The layers are taken in the order given (sorted by NN, so that the layers of a group need similar
    numbers of doublings); the doublings of a group continue until its largest NN, masked for the layers that have
    finished. With the Pade initial layer, the thermal source is that of an isothermal homogeneous layer,
    J = (E - R - T) 1 B (ic = 0).

    Inputs
    ______

    ic :: Fourier term
    idouble :: 1 for the Pade initial layer, 0 for the first-order initial layer
    mu(nmu) :: Quadrature points
    order(nlay) :: Indices of the scattering layers (the first nscat), sorted by NN
    NN(nlay), TAU0(nlay), OMEGA(nlay), BC(nlay) :: Number of doublings, initial optical depth, single scattering
                                                   albedo and Planck function of each layer
    GPP, GPM(nlay,nmu,nmu) :: Gamma++ and Gamma+- of each layer
    lw :: Lane work arrays (LaneWork)

    Outputs
    _______

    RL, TL(nlay,nmu,nmu), JL(nlay,nmu) :: R, T, J of the scattering layers
    '''
    nmu = len(nmu_t)
    L = len(lane_t)
    for ib in range(0, nscat, L):
        nb = min(L, nscat - ib)
        nmax = 0
        for l in range(L):
            k = order[ib + min(l, nb-1)]           #Unused lanes repeat the last layer of the group
            lw.tau0[l] = TAU0[k]
            lw.omega[l] = OMEGA[k]
            lw.bc[l] = BC[k]
            for a in range(nmu):
                for b in range(nmu):
                    lw.gpp[a, b, l] = GPP[k, a, b]
                    lw.gpm[a, b, l] = GPM[k, a, b]
            nmax = max(nmax, NN[k])

        if idouble == IDOUBLE_PADE:
            initial_layer_pade(lw.tau0, lw.gpp, lw.gpm, lw.r, lw.t, lw.P, lw.A, lw.B, lw.C, lw.D, lw.work,
                               nmu_t, lane_t)
            icd = 1        #J is not doubled
        else:
            initial_layer_first_order(ic, mu, lw.tau0, lw.omega, lw.bc, lw.gpp, lw.gpm, lw.r, lw.t, lw.j,
                                      nmu_t, lane_t)
            icd = ic

        for n in range(nmax):
            for l in range(L):
                lw.mask[l] = 1.0 if NN[order[ib + min(l, nb-1)]] > n else 0.0
            double_layers(icd, lw.mask, lw.r, lw.t, lw.j, lw.A, lw.B, lw.C, lw.D, lw.work, lw.v1, lw.v2,
                          nmu_t, lane_t)

        for l in range(nb):
            k = order[ib + l]
            for a in range(nmu):
                for b in range(nmu):
                    RL[k, a, b] = lw.r[a, b, l]
                    TL[k, a, b] = lw.t[a, b, l]
                if idouble == IDOUBLE_PADE:
                    if ic == 0:
                        s = 1.0
                        for b in range(nmu):
                            s -= lw.r[a, b, l] + lw.t[a, b, l]
                        JL[k, a] = s * lw.bc[l]
                    else:
                        JL[k, a] = 0.0
                else:
                    JL[k, a] = lw.j[a, l]


##############################################################################################################
##############################################################################################################
#                                    ADDING LAYERS AND RADIANCE AT THE OBSERVER
##############################################################################################################
##############################################################################################################

@njit(fastmath=True, cache=True)
def add_layer(r1, t1, j1, iscat1, R, T, J, A, B, C, D, inv, v1, v2, nmu_t):
    '''
    Add a homogeneous layer (r1,t1,j1) on top of a combination of layers (R,T,J), as NEMESIS addp.f

        Scattering layer:      A = (E - R r1)^-1,   R' = r1 + t1 A R t1,   T' = t1 A T,   J' = t1 A (R j1 + J) + j1
        Non-scattering layer:  t1 is diagonal: R' = t1 R t1,   T' = t1 T,   J' = j1 + t1 (R j1 + J)

    Inputs
    ______

    r1(nmu,nmu), t1(nmu,nmu), j1(nmu) :: R, T, J of the layer
    iscat1 :: 1 if the layer is scattering, 0 otherwise
    R(nmu,nmu), T(nmu,nmu), J(nmu) :: R, T, J of the combination below (updated in place)
    A, B, C, D(nmu,nmu), inv(nmu,2*nmu), v1, v2(nmu) :: Work arrays
    '''
    nmu = len(nmu_t)
    v = v1
    matvec_into(R, j1, v, nmu_t)
    for a in range(nmu):
        v[a] += J[a]

    if iscat1 == 1:
        matmul_into(R, r1, C, nmu_t)
        for a in range(nmu):
            for b in range(nmu):
                C[a, b] = (1.0 if a == b else 0.0) - C[a, b]
        invert_into(C, A, inv, nmu_t)
        matmul_into(t1, A, B, nmu_t)               #B = t1 A
        matvec_into(B, v, v2, nmu_t)
        for a in range(nmu):
            J[a] = v2[a] + j1[a]
        matmul_into(B, R, C, nmu_t)
        matmul_into(C, t1, D, nmu_t)               #D = t1 A R t1
        matmul_into(B, T, C, nmu_t)                #C = t1 A T
        for a in range(nmu):
            for b in range(nmu):
                R[a, b] = r1[a, b] + D[a, b]
                T[a, b] = C[a, b]
    else:
        for a in range(nmu):
            ta = t1[a, a]
            for b in range(nmu):
                T[a, b] = T[a, b] * ta
                R[a, b] = R[a, b] * ta * t1[b, b]
            J[a] = j1[a] + ta * v[a]

@njit(fastmath=True, cache=True)
def radiance_inside(ra, ta, ja, rb, tb, jb, u0pl, utmi, out, A, B, C, inv, v1, v2, nmu_t):
    '''
    Downward radiance at the interface between two combinations of layers, Plass et al. (1973) eq. 6

        I1+ = (E - R10 R12)^-1 (T01 I0+ + R10 T21 I2- + J01+ + R10 J21-)

    Inputs
    ______

    ra(nmu,nmu), ta(nmu,nmu), ja(nmu) :: R10, T01, J01+ of the layers above the interface
    rb(nmu,nmu), tb(nmu,nmu), jb(nmu) :: R12, T21, J21- of the layers below the interface
    u0pl(nmu) :: Downward radiance at the top
    utmi(nmu) :: Upward radiance at the bottom
    A, B, C(nmu,nmu), inv(nmu,2*nmu), v1, v2(nmu) :: Work arrays

    Outputs
    _______

    out(nmu) :: Downward radiance at the interface
    '''
    nmu = len(nmu_t)
    matmul_into(ra, rb, C, nmu_t)
    for a in range(nmu):
        for b in range(nmu):
            C[a, b] = (1.0 if a == b else 0.0) - C[a, b]
    invert_into(C, A, inv, nmu_t)
    matmul_into(ra, tb, B, nmu_t)
    matvec_into(B, utmi, v2, nmu_t)
    matvec_into(ta, u0pl, v1, nmu_t)
    for a in range(nmu):
        v1[a] += v2[a]
    matvec_into(ra, jb, v2, nmu_t)
    for a in range(nmu):
        v1[a] += v2[a] + ja[a]
    matvec_into(A, v1, out, nmu_t)

@njit(fastmath=True, cache=True)
def angle_quadrature(sol_ang, emiss_ang, mu):
    '''
    Quadrature points bracketing the solar and emission zenith angles, and the interpolation weights

    Inputs
    ______

    sol_ang :: Solar zenith angle (degrees; >90 if the Sun is below the horizon)
    emiss_ang :: Emission zenith angle (degrees, <= 90)
    mu(nmu) :: Quadrature points in decreasing order

    Outputs
    _______

    sunlit :: False if the Sun is below the horizon
    isol, iemm :: Index of the quadrature points bracketing the solar and emission directions (isol, isol+1)
    t, u :: Interpolation weights for the emission and solar directions
    '''
    nmu = len(mu)
    if sol_ang > 90.0:
        zmu0 = np.cos(np.radians(180.0 - sol_ang))
        sunlit = False
    else:
        zmu0 = np.cos(np.radians(sol_ang))
        sunlit = True
    zmu = np.cos(np.radians(emiss_ang))

    isol = 0
    for j in range(nmu-1):
        if zmu0 <= mu[j] and zmu0 > mu[j+1]:
            isol = j
    if zmu0 <= mu[nmu-1]:
        isol = nmu - 2

    iemm = 0
    for j in range(nmu-1):
        if zmu <= mu[j] and zmu > mu[j+1]:
            iemm = j
    if zmu <= mu[nmu-1]:
        iemm = nmu - 2

    u = (mu[isol] - zmu0) / (mu[isol] - mu[isol+1])
    t = (mu[iemm] - zmu) / (mu[iemm] - mu[iemm+1])
    return sunlit, isol, iemm, t, u


##############################################################################################################
##############################################################################################################
#                                          SPECTRAL CALCULATION
##############################################################################################################
##############################################################################################################

#Work arrays of the calculation of one spectrum row (one g-ordinate and wavelength)
#   RL, TL (nlay,nmu,nmu), JL (nlay,nmu), ISCL (nlay) :: R, T, J of each layer (in the order they are added) and
#                                                         whether it is scattering
#   GPP, GPM (nlay,nmu,nmu), NN, TAU0, OMEGA, BC (nlay) :: set-up of the scattering layers; order (nlay) :: their
#                                                           indices sorted by NN
#   R, T, J :: combination of layers; rs, ts, js :: surface; pplpl, pplmi :: phase matrices of a layer
#   u0pl, utmi, umi (nmu) :: radiances; yx (4) :: radiances at the quadrature directions bracketing the observer
#   active, conv1 (ngeom) :: Fourier expansion not yet converged, and converged at the previous term
RowWork = namedtuple('RowWork', ['RL', 'TL', 'JL', 'ISCL', 'GPP', 'GPM', 'NN', 'TAU0', 'OMEGA', 'BC', 'order',
                                 'R', 'T', 'J', 'rs', 'ts', 'js', 'pplpl', 'pplmi',
                                 'u0pl', 'utmi', 'umi', 'yx', 'active', 'conv1'])

@njit(cache=True)
def allocate_row_work(nmu, nlay, ngeom):
    return RowWork(np.zeros((nlay, nmu, nmu)), np.zeros((nlay, nmu, nmu)), np.zeros((nlay, nmu)),
                   np.zeros(nlay, dtype=np.int64),
                   np.zeros((nlay, nmu, nmu)), np.zeros((nlay, nmu, nmu)), np.zeros(nlay, dtype=np.int64),
                   np.zeros(nlay), np.zeros(nlay), np.zeros(nlay), np.zeros(nlay, dtype=np.int64),
                   np.zeros((nmu, nmu)), np.zeros((nmu, nmu)), np.zeros(nmu),
                   np.zeros((nmu, nmu)), np.zeros((nmu, nmu)), np.zeros(nmu),
                   np.zeros((nmu, nmu)), np.zeros((nmu, nmu)),
                   np.zeros(nmu), np.zeros(nmu), np.zeros(nmu), np.zeros(4),
                   np.zeros(ngeom, dtype=np.bool_), np.zeros(ngeom, dtype=np.bool_))

@njit(fastmath=True, cache=True)
def layer_matrices(ic, ig, iwave, mu, wtmu, bnu, taus, tauray, omegas_s, lfrac, lookdown, idouble, theta,
                   pw, PPLR, PMIR, rw, lw, nmu_t, lane_t):
    '''
    R, T and J of all layers for Fourier term ic, in the order in which they are added (from the bottom when
    looking down, from the top when looking up). Layers with no opacity and non-scattering layers are calculated
    directly; the scattering layers are set up here (phase matrices, Gamma matrices, number of doublings) and
    calculated LANES at a time (scattering_layers).

    Outputs
    _______

    rw.RL, rw.TL, rw.JL, rw.ISCL :: R, T, J of each layer and whether it is scattering
    '''
    nmu = len(nmu_t)
    nlay = taus.shape[2]
    ncont = pw.PPL.shape[0]
    nscat = 0
    for l in range(nlay):
        if lookdown:
            k = l
        else:
            k = nlay - 1 - l

        taut = taus[iwave, ig, k]
        bc = bnu[iwave, k]
        omega = min(max(omegas_s[iwave, ig, k], 0.0), 1.0)
        taur = tauray[iwave, k]
        tauscat = max(taut*omega - taur, 0.0)

        if taut == 0.0:
            rw.ISCL[l] = 0
            for a in range(nmu):
                for b in range(nmu):
                    rw.RL[l, a, b] = 0.0
                    rw.TL[l, a, b] = 1.0 if a == b else 0.0
                rw.JL[l, a] = 0.0
            continue

        omega = (tauscat + taur) / taut
        if omega == 0.0:
            rw.ISCL[l] = 0
            layer_non_scattering(mu, taut, bc, rw.RL[l], rw.TL[l], rw.JL[l], nmu_t)
            continue

        #Scattering layer: phase matrices (Rayleigh + aerosol populations), Gamma matrices and doublings
        rw.ISCL[l] = 1
        fray = taur / (tauscat + taur)
        fcld = tauscat / (tauscat + taur)
        for a in range(nmu):
            for b in range(nmu):
                rw.pplpl[a, b] = fray * PPLR[ic, a, b]
                rw.pplmi[a, b] = fray * PMIR[ic, a, b]
        for icont in range(ncont):
            frac = lfrac[iwave, icont, k]
            for a in range(nmu):
                for b in range(nmu):
                    rw.pplpl[a, b] += fcld * pw.PPL[icont, ic, a, b] * frac
                    rw.pplmi[a, b] += fcld * pw.PMI[icont, ic, a, b] * frac
        gamma_matrices(ic, mu, wtmu, rw.pplpl, rw.pplmi, omega, rw.GPP[l], rw.GPM[l], nmu_t)
        if idouble == IDOUBLE_PADE:
            nn, tau0 = doublings_pade(taut, rw.GPP[l], rw.GPM[l], theta, nmu_t)
        else:
            nn, tau0 = doublings_first_order(taut)
        rw.NN[l] = nn
        rw.TAU0[l] = tau0
        rw.OMEGA[l] = omega
        rw.BC[l] = bc

        #Insert in the list of scattering layers sorted by number of doublings
        i = nscat
        while i > 0 and rw.NN[rw.order[i-1]] > nn:
            rw.order[i] = rw.order[i-1]
            i -= 1
        rw.order[i] = l
        nscat += 1

    scattering_layers(ic, idouble, mu, rw.order, nscat, rw.NN, rw.TAU0, rw.OMEGA, rw.BC, rw.GPP, rw.GPM,
                      rw.RL, rw.TL, rw.JL, lw, nmu_t, lane_t)

@njit(fastmath=True, cache=True)
def spectrum_row(ig, iwave, mu, wtmu, xfac, radg, sol_angs, emiss_angs, solar, aphis, lowbc, brdf_matrix, nf,
                 bnu, taus, tauray, omegas_s, lfrac, lookdown, idouble, theta, wphi,
                 pw, PPLR, PMIR, rad, ws, rw, lw, nmu_t, lane_t):
    '''
    Radiance in all geometries for one g-ordinate and wavelength, adding the azimuthal Fourier terms until
    convergence in each geometry

    Inputs
    ______

    ig, iwave :: g-ordinate and wavelength indices
    pw :: Phase work arrays of this wavelength (phase_functions_wavelength)
    PPLR, PMIR(nf+1,nmu,nmu) :: Phase matrices of Rayleigh scattering
    ws, rw, lw :: Work arrays (MatrixWork, RowWork, LaneWork)
    (other inputs as scloud11wave_core, with mu and wtmu in decreasing order of mu)

    Outputs
    _______

    rad(ngeom) :: Radiance in each geometry
    '''
    nmu = len(nmu_t)
    nlay = taus.shape[2]
    ngeom = len(emiss_angs)
    R, T, J, rs, ts, js = rw.R, rw.T, rw.J, rw.rs, rw.ts, rw.js
    u0pl, utmi, umi, yx = rw.u0pl, rw.utmi, rw.umi, rw.yx

    for ip in range(ngeom):
        rad[ip] = 0.0
        rw.active[ip] = True
        rw.conv1[ip] = False

    for ic in range(nf+1):

        nactive = 0
        for ip in range(ngeom):
            if rw.active[ip]:
                nactive += 1
        if nactive == 0:
            break

        if ic >= pw.nterms[0]:
            phase_matrices_fourier_term(ic, wphi, wtmu, pw, nmu_t)

        #R, T, J of the layers
        layer_matrices(ic, ig, iwave, mu, wtmu, bnu, taus, tauray, omegas_s, lfrac, lookdown, idouble, theta,
                       pw, PPLR, PMIR, rw, lw, nmu_t, lane_t)

        #R, T, J of the surface and of the combination of layers
        surface_defined = False
        if lowbc > 0:
            for a in range(nmu):
                js[a] = radg[iwave, a]          #Emissivity is already included in radg
                for b in range(nmu):
                    rs[a, b] = 2.0 * (brdf_matrix[iwave, a, b, ic] * np.pi) * mu[b] * wtmu[b] * xfac
                    ts[a, b] = 0.0
            if lookdown:
                surface_defined = True
                for a in range(nmu):
                    J[a] = js[a]
                    for b in range(nmu):
                        R[a, b] = rs[a, b]
                        T[a, b] = ts[a, b]

        for l in range(nlay):
            if l == 0 and not surface_defined:
                for a in range(nmu):
                    J[a] = rw.JL[l, a]
                    for b in range(nmu):
                        R[a, b] = rw.RL[l, a, b]
                        T[a, b] = rw.TL[l, a, b]
            else:
                add_layer(rw.RL[l], rw.TL[l], rw.JL[l], rw.ISCL[l], R, T, J, ws.A, ws.B, ws.C, ws.D, ws.inv,
                          ws.v1, ws.v2, nmu_t)

        if ic != 0:
            for a in range(nmu):
                J[a] = 0.0

        #Radiance at the observer, interpolated between the quadrature directions
        for ip in range(ngeom):
            if not rw.active[ip]:
                continue

            emiss_ang = emiss_angs[ip]
            if emiss_ang > 90.0:
                emiss_ang = 180.0 - emiss_ang
            sunlit, isol, iemm, t, u = angle_quadrature(sol_angs[ip], emiss_ang, mu)
            sol = solar[iwave] if sunlit else 0.0

            for a in range(nmu):
                u0pl[a] = 0.0
                if ic == 0:
                    utmi[a] = radg[iwave, a]
                else:
                    utmi[a] = 0.0

            ico = 0
            for imu0 in range(isol, isol+2):
                u0pl[imu0] = sol / (2.0 * np.pi * wtmu[imu0])
                if lookdown:
                    #Upward radiance at the top: R I0+ + T I2- + J
                    matvec_into(T, utmi, umi, nmu_t)
                    for a in range(nmu):
                        umi[a] += R[a, imu0] * u0pl[imu0] + J[a]
                elif lowbc == 0:
                    #Downward radiance at the bottom: T I0+ + R I2- + J
                    matvec_into(R, utmi, umi, nmu_t)
                    for a in range(nmu):
                        umi[a] += T[a, imu0] * u0pl[imu0] + J[a]
                else:
                    #Downward radiance just above the surface
                    radiance_inside(R, T, J, rs, ts, js, u0pl, utmi, umi, ws.A, ws.B, ws.C, ws.inv, ws.v1, ws.v2,
                                    nmu_t)
                for imu in range(iemm, iemm+2):
                    yx[ico] = umi[imu]
                    ico += 1
                u0pl[imu0] = 0.0

            drad = ((1.0-t)*(1.0-u)*yx[0] + t*(1.0-u)*yx[1] + t*u*yx[3] + (1.0-t)*u*yx[2]) \
                * np.cos(ic * aphis[ip] * np.pi / 180.0)
            if ic > 0:
                drad *= 2.0

            rad[ip] += drad
            conv = abs(drad / rad[ip])
            if conv < FOURIER_TOLERANCE and rw.conv1[ip]:
                rw.active[ip] = False
            rw.conv1[ip] = conv < FOURIER_TOLERANCE

@njit(fastmath=True, cache=True, nogil=True)
def spectrum_wavelengths(iw0, iw1, istep, phasarr, radg, sol_angs, emiss_angs, solar, aphis, lowbc, brdf_matrix,
                         mu, wtmu, nf, bnu, taus, tauray, omegas_s, imie, lfrac, idouble, theta, shared_grid,
                         jx, dx, dxx, cpl, cmi, wphi, PPLR, PMIR, rad, nmu_t, lane_t):
    '''
    Radiance for the wavelengths iw0, iw0+istep, ... (< iw1) and all g-ordinates, with the phase functions
    evaluated once per wavelength. Work arrays are allocated here and the GIL is released, so calls for different
    groups of wavelengths can run in parallel threads.

    Outputs
    _______

    rad(ngeom,ng,nwave) :: Radiance (only the wavelengths of this call are written)
    nfail :: Number of Hansen normalisations that did not converge
    '''
    nmu = len(nmu_t)
    ncont = phasarr.shape[0]
    ng = taus.shape[1]
    nlay = taus.shape[2]
    ngeom = len(emiss_angs)
    nphi = wphi.shape[1] - 1
    xfac = 0.5 / np.sum(mu * wtmu)
    lookdown = emiss_angs[0] < 90.0

    ws = allocate_matrix_work(nmu)
    rw = allocate_row_work(nmu, nlay, ngeom)
    lw = allocate_lane_work(nmu, len(lane_t))
    pw = allocate_phase_work(ncont, nmu, nf, nphi)
    radrow = np.zeros(ngeom)

    for iwave in range(iw0, iw1, istep):
        phase_functions_wavelength(iwave, phasarr, imie, shared_grid, jx, dx, dxx, cpl, cmi, pw, nmu_t)
        for ig in range(ng):
            spectrum_row(ig, iwave, mu, wtmu, xfac, radg, sol_angs, emiss_angs, solar, aphis, lowbc, brdf_matrix,
                         nf, bnu, taus, tauray, omegas_s, lfrac, lookdown, idouble, theta, wphi,
                         pw, PPLR, PMIR, radrow, ws, rw, lw, nmu_t, lane_t)
            for ip in range(ngeom):
                rad[ip, ig, iwave] = radrow[ip]
    return pw.nfail[0]


##############################################################################################################
##############################################################################################################
#                                             MAIN FUNCTION
##############################################################################################################
##############################################################################################################

#Inputs of the multiple scattering calculation that only depend on the quadrature and the phase functions
AngularInputs = namedtuple('AngularInputs', ['mu', 'wtmu', 'radg', 'phasarr', 'cpl', 'cmi', 'wphi', 'shared_grid',
                                             'jx', 'dx', 'dxx', 'PPLR', 'PMIR', 'nfail'])


def prepare_angular_inputs(phasarr, radg, mu1, wt1, nf, nphi, imie, iray, nmu_t):
    """
    Inputs of scloud11wave_core (and of the adjoint) that do not depend on wavelength: quadrature points in decreasing
    order (and the ground radiance in the same order), scattering angle grid (cpl, cmi), azimuth weights, the
    interpolation brackets of tabulated phase functions defined on a common grid (shared_grid), and the Rayleigh
    phase matrices of each Fourier term (nfail: Hansen normalisations that did not converge)
    """
    nmu = len(mu1)
    ncont = phasarr.shape[0]
    mu = np.asarray(mu1, dtype=float)[::-1].copy()
    wtmu = np.asarray(wt1, dtype=float)[::-1].copy()
    radg = np.ascontiguousarray(np.asarray(radg, dtype=float)[:, ::-1])

    cpl, cmi = scattering_angle_grid(mu, nphi)
    wphi = azimuth_weights(nf, nphi)
    phasarr = np.ascontiguousarray(phasarr, dtype=float)
    shared_grid = False
    jx = np.zeros((2, nmu, nmu, nphi+1), dtype=np.int64)
    dx = np.zeros((2, nmu, nmu, nphi+1))
    dxx = np.ones((2, nmu, nmu, nphi+1))
    if imie != 0 and ncont > 0:
        xmu = phasarr[0, 0, 1, :]
        if np.all(phasarr[:, :, 1, :] == xmu) and np.all(np.diff(xmu) > 0):
            shared_grid = True
            jx[0], dx[0], dxx[0] = interpolation_brackets(xmu, cpl)
            jx[1], dx[1], dxx[1] = interpolation_brackets(xmu, cmi)

    if iray > 0:
        PPLR, PMIR, nfail = rayleigh_phase_matrices(cpl, cmi, wtmu, wphi, nmu_t)
    else:
        PPLR = np.zeros((nf+1, nmu, nmu))
        PMIR = np.zeros((nf+1, nmu, nmu))
        nfail = 0
    return AngularInputs(mu, wtmu, radg, phasarr, cpl, cmi, wphi, shared_grid, jx, dx, dxx, PPLR, PMIR, nfail)


def run_wavelength_groups(fn, nwave, nthreads, args, args_after=()):
    """
    Calls fn(igroup, nwave, ngroup, *args, *args_after) for interleaved groups of wavelengths (igroup, igroup+ngroup,
    ...), in parallel threads if nthreads > 1 (fn must release the GIL), and returns the sum of the results (the
    number of Hansen normalisations that did not converge)
    """
    if nthreads is None or nthreads <= 1 or nwave == 1:
        return fn(0, nwave, 1, *args, *args_after)
    from concurrent.futures import ThreadPoolExecutor
    ngroup = min(nwave, 4*nthreads)
    with ThreadPoolExecutor(max_workers=nthreads) as executor:
        jobs = [executor.submit(fn, igroup, nwave, ngroup, *args, *args_after) for igroup in range(ngroup)]
        return sum(job.result() for job in jobs)


def scloud11wave_core(phasarr, radg, sol_angs, emiss_angs, solar, aphis, lowbc, brdf_matrix, mu1, wt1, nf,
                      vwaves, bnu, taus, tauray, omegas_s, nphi, iray, imie, lfrac,
                      idouble=DoublingStartLayerEnum.PADE, theta=PADE_THETA, nthreads=1):
    """
    Calculate spectrum using the adding-doubling method.

    Parameters
    ----------
    phasarr(NMODES,NWAVE,2,NPHAS):
        Contains phase functions (phasarr[:,:,0,:]) and corresponding angle grids (phasarr[:,:,1,:]).
        If imie=0, phasarr[:,:,0,0:3] are the double Henyey-Greenstein parameters (f,g1,g2).
        Otherwise, the phase functions are tabulated on the increasing cos(theta) grid phasarr[:,:,1,:]
    radg(NWAVE,NMU):
        Incident intensity at the bottom of the atm
    sol_angs(NPATH):
        Solar zenith angle (degrees)
    emiss_angs(NPATH):
        Emission zenith angle (degrees)
    solar(NWAVE):
        Incident solar flux at the top of the atm
    aphis(NPATH):
        Azimuth angle between Sun and observer
    lowbc:
        Lower boundary condition: 0 = thermal (no surface), 1 = Lambert reflection (surface)
    brdf_matrix(NWAVE,NMU,NMU,NF+1):
        Decomposed BRDF matrix of the surface
    mu1(NMU):
        Zenith angle quadrature points (increasing)
    wt1(NMU):
        Zenith angle quadrature weights
    nf:
        Maximum number of terms in azimuth Fourier expansion
    vwaves(NWAVE):
        Input wavelengths.
    bnu(NWAVE,NLAY):
        Mean Planck function in each layer
    taus(NWAVE,NG,NLAY):
        Total optical thickness of each layer
    tauray(NWAVE,NLAY):
        Rayleigh optical thickness of each layer
    omegas_s(NWAVE,NG,NLAY):
        Single scattering albedo of each layer (aerosol + Rayleigh scattering)
    nphi:
        Number of azimuth integration ordinates
    iray:
        Flag for using rayleigh scattering
    imie:
        Flag for phase function type (0 = double Henyey-Greenstein, otherwise tabulated)
    lfrac(NWAVE,NCONT,NLAY):
        Fraction of scattering contributed by each type in each layer
    idouble:
        Method for the initial layer of the doubling (DoublingStartLayerEnum, default PADE)
    theta:
        Maximum tau0*||K|| of the Pade initial layer
    nthreads:
        Number of threads for the calculation over wavelengths (default 1, serial). Use more threads for a
        single forward model; keep 1 when forward models already run in several processes.

    Returns
    -------
    rad(NPATH,NG,NWAVE):
        Upwards radiance at each wavelength
    """

    emiss_angs = np.asarray(emiss_angs, dtype=float)
    if not (np.all(emiss_angs < 90) or np.all(emiss_angs > 90)):
        raise ValueError("Emission angles are a mix of values above and below 90 degrees.")

    nwave = len(vwaves)
    ng = taus.shape[1]
    ngeom = len(emiss_angs)
    nmu = len(mu1)
    nmu_t = (0,) * nmu
    lane_t = (0,) * LANES
    ncont = phasarr.shape[0]
    imie = int(imie)
    iray = int(iray)
    lowbc = int(lowbc)
    idouble = int(idouble)
    nf = int(nf)
    nphi = int(nphi)

    #Quadrature points in decreasing order, angular grids and Rayleigh phase matrices
    s = prepare_angular_inputs(phasarr, radg, mu1, wt1, nf, nphi, imie, iray, nmu_t)

    args = (s.phasarr, s.radg, np.asarray(sol_angs, dtype=float), emiss_angs, np.asarray(solar, dtype=float),
            np.asarray(aphis, dtype=float), lowbc, np.ascontiguousarray(brdf_matrix, dtype=float), s.mu, s.wtmu, nf,
            np.ascontiguousarray(bnu, dtype=float), np.ascontiguousarray(taus, dtype=float),
            np.ascontiguousarray(tauray, dtype=float), np.ascontiguousarray(omegas_s, dtype=float), imie,
            np.ascontiguousarray(lfrac, dtype=float), idouble, float(theta), s.shared_grid, s.jx, s.dx, s.dxx,
            s.cpl, s.cmi, s.wphi, s.PPLR, s.PMIR)

    rad = np.zeros((ngeom, ng, nwave))
    nfail = s.nfail + run_wavelength_groups(spectrum_wavelengths, nwave, nthreads, args, (rad, nmu_t, lane_t))

    if nfail > 0:
        _lgr.warning(f'scloud11wave_core :: Hansen normalisation of the phase matrices failed to converge {nfail} times; '
                     'those phase matrices were left uncorrected')

    return rad
