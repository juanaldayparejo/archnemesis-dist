#!/usr/local/bin/python3
# -*- coding: utf-8 -*-
#
# archNEMESIS - Python implementation of the NEMESIS radiative transfer and retrieval code
# Multiple_Scattering_Adjoint.py - Derivatives of the multiple scattering calculation (reverse mode).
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
Derivatives of the adding-doubling multiple scattering calculation of Multiple_Scattering_Core.py, calculated in
reverse mode (adjoint): for each g-ordinate, wavelength and Fourier term, the calculation is done once while the
intermediate matrices are stored (the tape), and the derivatives of the radiance with respect to all the inputs of
the layers are then obtained in one backward sweep through the read-out, the adding of the layers, the doublings
and the initial layer.

The layers are described by their natural variables:

    tau (TAUTOT), tau_R (TAURAY), tau_C,j (TAUCLSCAT of aerosol population j), B (Planck function)

with the scattering optical depth Ssc = tau_R + sum_j tau_C,j and the scattering-weighted phase matrices
Z+- = tau_R P_R+- + sum_j tau_C,j P_j+-. In these variables, the matrices of the initial layer are linear in
2**-NN (tau, Z) (Gamma = M^-1 (E - c Z+ W / tau), ...), which keeps the derivatives simple. The single scattering
albedo and the fractions of each population used by scloud11wave_core are omega = Ssc/tau and
lfrac_j = tau_C,j/(Ssc - tau_R).

Layers without scattering are calculated as in the core (T = exp(-tau/mu)), but their derivatives with respect
to tau_R and tau_C,j (adding scattering to a clear layer) are obtained from the doubling calculation at Z = 0.

Names: variables ending in b (Rb, Tb, Jb, taub, ...) and the arguments named *bar are derivatives of the radiance
with respect to the variable without the suffix ("bar" in reverse-mode notation). The work structures are tp (the
tape of one row: matrices of each layer and intermediate results of the doublings, RowTape), rw (RowAdjointWork),
aw (AdjointLaneWork), and from Multiple_Scattering_Core ws (matrix work), lw (lane work) and pw (phase work).
Some core functions also return intermediate results in their work arrays, which the adjoint reuses: add_layer
leaves (E - R r1)^-1 in ws.A, and initial_layer_pade its intermediate matrices in its work arguments.
"""

from collections import namedtuple

import numpy as np
from numba import njit

from archnemesis.enum import DoublingStartLayerEnum
from archnemesis.Multiple_Scattering_Core import (
    LANES, PADE_THETA, FOURIER_TOLERANCE, IDOUBLE_PADE, prepare_angular_inputs, run_wavelength_groups,
    matmul_into, matvec_into, invert_into,
    lane_zero, lane_splat, lane_load, lane_store, lane_load1, lane_store1, lane_load0,
    lane_add, lane_sub, lane_mul, lane_fma, lane_where,
    matmul_lanes, matvec_lanes,
    gamma_matrices, doublings_first_order, doublings_pade, initial_layer_first_order, initial_layer_pade,
    double_layers, layer_non_scattering, add_layer, angle_quadrature,
    scattering_angle_grid, azimuth_weights,
    allocate_matrix_work, allocate_lane_work, allocate_phase_work,
    phase_functions_wavelength, phase_matrices_fourier_term,
)

import archnemesis.cfg.logs as logging
_lgr = logging.getLogger(__name__)


##############################################################################################################
##############################################################################################################
#                                  TRANSPOSED PRODUCTS AND INVERSE DERIVATIVE
##############################################################################################################
##############################################################################################################

@njit(fastmath=True, cache=True, inline='always')
def matmul_tn_into(A, B, C, nmu_t):
    '''
    C = A^T @ B (C must not be A or B)
    '''
    nmu = len(nmu_t)
    for i in range(nmu):
        for j in range(nmu):
            s = 0.0
            for k in range(nmu):
                s += A[k, i] * B[k, j]
            C[i, j] = s

@njit(fastmath=True, cache=True, inline='always')
def matmul_nt_into(A, B, C, nmu_t):
    '''
    C = A @ B^T (C must not be A or B)
    '''
    nmu = len(nmu_t)
    for i in range(nmu):
        for j in range(nmu):
            s = 0.0
            for k in range(nmu):
                s += A[i, k] * B[j, k]
            C[i, j] = s

@njit(fastmath=True, cache=True)
def inverse_vjp_into(A, Abar, Xbar, tmp, nmu_t):
    '''
    Derivative through a matrix inverse: for A = X^-1, Xbar = -A^T Abar A^T
    '''
    nmu = len(nmu_t)
    matmul_tn_into(A, Abar, tmp, nmu_t)
    matmul_nt_into(tmp, A, Xbar, nmu_t)
    for i in range(nmu):
        for j in range(nmu):
            Xbar[i, j] = -Xbar[i, j]

@njit(fastmath=True, cache=True)
def matmul_tn_lanes(A, B, C, nmu_t, lane_t):
    '''
    C = A^T @ B for the LANES matrices of (nmu,nmu,LANES) arrays
    '''
    nmu = len(nmu_t)
    for i in range(nmu):
        for j in range(nmu):
            acc = lane_zero(lane_t)
            for k in range(nmu):
                acc = lane_fma(lane_load(A, k, i, lane_t), lane_load(B, k, j, lane_t), acc)
            lane_store(C, i, j, acc)

@njit(fastmath=True, cache=True)
def matmul_nt_lanes(A, B, C, nmu_t, lane_t):
    '''
    C = A @ B^T for the LANES matrices of (nmu,nmu,LANES) arrays
    '''
    nmu = len(nmu_t)
    for i in range(nmu):
        for j in range(nmu):
            acc = lane_zero(lane_t)
            for k in range(nmu):
                acc = lane_fma(lane_load(A, i, k, lane_t), lane_load(B, j, k, lane_t), acc)
            lane_store(C, i, j, acc)

@njit(fastmath=True, cache=True)
def inverse_vjp_lanes(A, Abar, Xbar, tmp, nmu_t, lane_t):
    '''
    Derivative through matrix inverses (LANES at a time): for A = X^-1, Xbar = -A^T Abar A^T
    '''
    nmu = len(nmu_t)
    matmul_tn_lanes(A, Abar, tmp, nmu_t, lane_t)
    matmul_nt_lanes(tmp, A, Xbar, nmu_t, lane_t)
    m1 = lane_splat(-1.0, lane_t)
    for i in range(nmu):
        for j in range(nmu):
            lane_store(Xbar, i, j, lane_mul(m1, lane_load(Xbar, i, j, lane_t)))

@njit(fastmath=True, cache=True)
def add_into_lanes(X, Y, nmu_t, lane_t):
    '''
    X += Y for (nmu,nmu,LANES) arrays
    '''
    nmu = len(nmu_t)
    for i in range(nmu):
        for j in range(nmu):
            lane_store(X, i, j, lane_add(lane_load(X, i, j, lane_t), lane_load(Y, i, j, lane_t)))

@njit(fastmath=True, cache=True)
def add_scaled_into_lanes(X, s, Y, nmu_t, lane_t):
    '''
    X += s Y for (nmu,nmu,LANES) arrays and a scalar s
    '''
    nmu = len(nmu_t)
    sv = lane_splat(s, lane_t)
    for i in range(nmu):
        for j in range(nmu):
            lane_store(X, i, j, lane_fma(sv, lane_load(Y, i, j, lane_t), lane_load(X, i, j, lane_t)))


##############################################################################################################
##############################################################################################################
#                              DERIVATIVES OF THE DOUBLING AND OF THE INITIAL LAYER
##############################################################################################################
##############################################################################################################

#Work arrays of the derivatives of LANES layers (lane axis last)
#   rb, tb (nmu,nmu,LANES), jb (nmu,LANES) :: derivatives with respect to R, T, J of the layers
#   B, C, Bb, Cb, Ab, X1, X2, X3 (nmu,nmu,LANES) :: temporaries;  v1, v2, w1, w2 (nmu,LANES) :: vectors
#   Q (14,nmu,nmu,LANES) :: derivatives of the Pade initial layer;  mask (LANES) :: doubling mask
AdjointLaneWork = namedtuple('AdjointLaneWork', ['rb', 'tb', 'jb', 'B', 'C', 'Bb', 'Cb', 'Ab', 'X1', 'X2', 'X3',
                                                 'v1', 'v2', 'w1', 'w2', 'Q', 'mask'])

@njit(cache=True)
def allocate_adjoint_lane_work(nmu, L):
    def m():
        return np.zeros((nmu, nmu, L))
    return AdjointLaneWork(m(), m(), np.zeros((nmu, L)), m(), m(), m(), m(), m(), m(), m(), m(),
                           np.zeros((nmu, L)), np.zeros((nmu, L)), np.zeros((nmu, L)), np.zeros((nmu, L)),
                           np.zeros((14, nmu, nmu, L)), np.zeros(L))

@njit(fastmath=True, cache=True)
def double_layers_vjp(ic, mask, r, t, j, A, aw, nmu_t, lane_t):
    '''
    Derivatives through one doubling step (double_layers) of LANES layers, in the lanes where mask is non-zero
    (in the others, the derivatives pass unchanged).

    The step is: X = E - R R, A = X^-1, B = T A, R' = R + B R T, T' = B T, J' = J + B (R J + J) (ic = 0).

    Inputs
    ______

    ic :: Fourier term
    mask(LANES) :: Non-zero for the layers that were doubled in this step
    r, t(nmu,nmu,LANES), j(nmu,LANES) :: R, T, J before the step
    A(nmu,nmu,LANES) :: (E - R R)^-1 of the step
    aw.rb, aw.tb, aw.jb :: Derivatives with respect to R', T', J' (on input) and R, T, J (on output)
    '''
    nmu = len(nmu_t)
    m = lane_load0(mask, lane_t)
    B, C, Bb, Cb, Ab, X1, X2, X3 = aw.B, aw.C, aw.Bb, aw.Cb, aw.Ab, aw.X1, aw.X2, aw.X3
    rb, tb, jb = aw.rb, aw.tb, aw.jb

    matmul_lanes(t, A, B, nmu_t, lane_t)                    #B = T A
    matmul_lanes(B, r, C, nmu_t, lane_t)                    #C = B R

    #T' = B T: Bb = Tb' T^T, Tb = B^T Tb'
    matmul_nt_lanes(tb, t, Bb, nmu_t, lane_t)
    matmul_tn_lanes(B, tb, X1, nmu_t, lane_t)               #X1 accumulates Tb
    #R' = R + C T: Cb = Rb' T^T, Tb += C^T Rb'
    matmul_nt_lanes(rb, t, Cb, nmu_t, lane_t)
    matmul_tn_lanes(C, rb, X2, nmu_t, lane_t)
    add_into_lanes(X1, X2, nmu_t, lane_t)
    #C = B R: Bb += Cb R^T, Rb = Rb' + B^T Cb
    matmul_nt_lanes(Cb, r, X2, nmu_t, lane_t)
    add_into_lanes(Bb, X2, nmu_t, lane_t)
    matmul_tn_lanes(B, Cb, X3, nmu_t, lane_t)               #X3 accumulates Rb
    add_into_lanes(X3, rb, nmu_t, lane_t)
    if ic == 0:
        #J' = J + B v, v = R J + J: Bb += Jb' v^T, vb = B^T Jb', Rb += vb J^T, Jb = Jb' + R^T vb + vb
        matvec_lanes(r, j, aw.v1, nmu_t, lane_t)
        for a in range(nmu):
            lane_store1(aw.v1, a, lane_add(lane_load1(aw.v1, a, lane_t), lane_load1(j, a, lane_t)))
        for a in range(nmu):
            ja = lane_load1(jb, a, lane_t)
            for b in range(nmu):
                lane_store(Bb, a, b, lane_fma(ja, lane_load1(aw.v1, b, lane_t), lane_load(Bb, a, b, lane_t)))
        for a in range(nmu):
            acc = lane_zero(lane_t)
            for b in range(nmu):
                acc = lane_fma(lane_load(B, b, a, lane_t), lane_load1(jb, b, lane_t), acc)
            lane_store1(aw.v2, a, acc)                      #vb
        for a in range(nmu):
            va = lane_load1(aw.v2, a, lane_t)
            for b in range(nmu):
                lane_store(X3, a, b, lane_fma(va, lane_load1(j, b, lane_t), lane_load(X3, a, b, lane_t)))
        for a in range(nmu):
            acc = lane_add(lane_load1(jb, a, lane_t), lane_load1(aw.v2, a, lane_t))
            for b in range(nmu):
                acc = lane_fma(lane_load(r, b, a, lane_t), lane_load1(aw.v2, b, lane_t), acc)
            lane_store1(aw.w1, a, acc)
        for a in range(nmu):
            lane_store1(jb, a, lane_where(m, lane_load1(aw.w1, a, lane_t), lane_load1(jb, a, lane_t)))
    #B = T A: Tb += Bb A^T, Ab = T^T Bb
    matmul_nt_lanes(Bb, A, X2, nmu_t, lane_t)
    add_into_lanes(X1, X2, nmu_t, lane_t)
    matmul_tn_lanes(t, Bb, Ab, nmu_t, lane_t)
    #A = X^-1, X = E - R R: Rb -= Xb R^T + R^T Xb
    inverse_vjp_lanes(A, Ab, Cb, X2, nmu_t, lane_t)          #Cb = Xb
    matmul_nt_lanes(Cb, r, X2, nmu_t, lane_t)
    add_scaled_into_lanes(X3, -1.0, X2, nmu_t, lane_t)
    matmul_tn_lanes(r, Cb, X2, nmu_t, lane_t)
    add_scaled_into_lanes(X3, -1.0, X2, nmu_t, lane_t)

    for a in range(nmu):
        for b in range(nmu):
            lane_store(rb, a, b, lane_where(m, lane_load(X3, a, b, lane_t), lane_load(rb, a, b, lane_t)))
            lane_store(tb, a, b, lane_where(m, lane_load(X1, a, b, lane_t), lane_load(tb, a, b, lane_t)))

@njit(fastmath=True, cache=True)
def initial_layer_pade_vjp(P, Phi12, Phi21, r0, aw, Gpb, Gmb, nmu_t, lane_t):
    '''
    Derivatives through the Pade initial layer (initial_layer_pade) of LANES layers: from the derivatives with
    respect to R0, T0 (aw.rb, aw.tb, destroyed) to those with respect to Gp = tau0 Gamma++ and Gm = tau0 Gamma+-

    Inputs
    ______

    P(16,nmu,nmu,LANES) :: Intermediate matrices of initial_layer_pade (E, F, D11, D22, D11^-1, D11^-1 E, F D11^-1,
                           S, S^-1, G11, G12, G21 in P[0:12], Phi22^-1 in P[12])
    Phi12, Phi21(nmu,nmu,LANES) :: Blocks of the propagator
    r0(nmu,nmu,LANES) :: R0

    Outputs
    _______

    Gpb, Gmb(nmu,nmu,LANES) :: Derivatives with respect to Gp and Gm
    '''
    nmu = len(nmu_t)
    E, F, D11inv, AE, FA, Sinv = P[0], P[1], P[4], P[5], P[6], P[8]
    G11, G12, G21, H = P[9], P[10], P[11], P[12]
    Q = aw.Q
    Phib11, Phib12, Phib21, Phib22 = Q[0], Q[1], Q[2], Q[3]
    Eb, Fb, G11b, G12b, G21b, Sib, AEb, FAb, D11ib, Hb = Q[4], Q[5], Q[6], Q[7], Q[8], Q[9], Q[10], Q[11], Q[12], Q[13]
    rb, tb, X1, X2 = aw.rb, aw.tb, aw.X1, aw.X2
    half = lane_splat(0.5, lane_t)

    #T0 = Phi11 + Phi12 R0, R0 = -H Phi21, H = Phi22^-1
    for a in range(nmu):
        for b in range(nmu):
            lane_store(Phib11, a, b, lane_load(tb, a, b, lane_t))
    matmul_nt_lanes(tb, r0, Phib12, nmu_t, lane_t)
    matmul_tn_lanes(Phi12, tb, X1, nmu_t, lane_t)
    add_into_lanes(rb, X1, nmu_t, lane_t)
    matmul_nt_lanes(rb, Phi21, Hb, nmu_t, lane_t)
    matmul_tn_lanes(H, rb, Phib21, nmu_t, lane_t)
    for a in range(nmu):
        for b in range(nmu):
            lane_store(Hb, a, b, lane_mul(lane_splat(-1.0, lane_t), lane_load(Hb, a, b, lane_t)))
            lane_store(Phib21, a, b, lane_mul(lane_splat(-1.0, lane_t), lane_load(Phib21, a, b, lane_t)))
    inverse_vjp_lanes(H, Hb, Phib22, X1, nmu_t, lane_t)

    #Phi = S^-1 Psi S: derivatives with respect to the blocks of Psi (stored in Phib11..Phib22, in place)
    for a in range(nmu):
        for b in range(nmu):
            f11 = lane_load(Phib11, a, b, lane_t)
            f12 = lane_load(Phib12, a, b, lane_t)
            f21 = lane_load(Phib21, a, b, lane_t)
            f22 = lane_load(Phib22, a, b, lane_t)
            lane_store(Phib11, a, b, lane_mul(half, lane_add(lane_add(f11, f12), lane_add(f21, f22))))
            lane_store(Phib12, a, b, lane_mul(half, lane_sub(lane_add(f11, f21), lane_add(f12, f22))))
            lane_store(Phib21, a, b, lane_mul(half, lane_sub(lane_add(f11, f12), lane_add(f21, f22))))
            lane_store(Phib22, a, b, lane_mul(half, lane_sub(lane_add(f11, f22), lane_add(f12, f21))))
    Psib11, Psib12, Psib21, Psib22 = Phib11, Phib12, Phib21, Phib22

    #Psi11 = I + G12 F, Psi12 = G11 E, Psi21 = S^-1 F, Psi22 = I + G21 E
    matmul_nt_lanes(Psib11, F, G12b, nmu_t, lane_t)
    matmul_tn_lanes(G12, Psib11, Fb, nmu_t, lane_t)
    matmul_nt_lanes(Psib12, E, G11b, nmu_t, lane_t)
    matmul_tn_lanes(G11, Psib12, Eb, nmu_t, lane_t)
    matmul_nt_lanes(Psib21, F, Sib, nmu_t, lane_t)
    matmul_tn_lanes(Sinv, Psib21, X1, nmu_t, lane_t)
    add_into_lanes(Fb, X1, nmu_t, lane_t)
    matmul_nt_lanes(Psib22, E, G21b, nmu_t, lane_t)
    matmul_tn_lanes(G21, Psib22, X1, nmu_t, lane_t)
    add_into_lanes(Eb, X1, nmu_t, lane_t)

    #G11 = D11^-1 + G12 FA / 2
    for a in range(nmu):
        for b in range(nmu):
            lane_store(D11ib, a, b, lane_load(G11b, a, b, lane_t))
    matmul_nt_lanes(G11b, FA, X1, nmu_t, lane_t)
    add_scaled_into_lanes(G12b, 0.5, X1, nmu_t, lane_t)
    matmul_tn_lanes(G12, G11b, FAb, nmu_t, lane_t)
    for a in range(nmu):
        for b in range(nmu):
            lane_store(FAb, a, b, lane_mul(half, lane_load(FAb, a, b, lane_t)))
    #G21 = S^-1 FA / 2
    matmul_nt_lanes(G21b, FA, X1, nmu_t, lane_t)
    add_scaled_into_lanes(Sib, 0.5, X1, nmu_t, lane_t)
    matmul_tn_lanes(Sinv, G21b, X1, nmu_t, lane_t)
    add_scaled_into_lanes(FAb, 0.5, X1, nmu_t, lane_t)
    #G12 = AE S^-1 / 2
    matmul_nt_lanes(G12b, Sinv, AEb, nmu_t, lane_t)
    for a in range(nmu):
        for b in range(nmu):
            lane_store(AEb, a, b, lane_mul(half, lane_load(AEb, a, b, lane_t)))
    matmul_tn_lanes(AE, G12b, X1, nmu_t, lane_t)
    add_scaled_into_lanes(Sib, 0.5, X1, nmu_t, lane_t)
    #S^-1: Sb = -S^-T Sib S^-T (into G21b, free now)
    Sb = G21b
    inverse_vjp_lanes(Sinv, Sib, Sb, X1, nmu_t, lane_t)
    #S = D22 - F AE / 4: D22b = Sb, Fb -= Sb AE^T / 4, AEb -= F^T Sb / 4
    D22b = G11b
    for a in range(nmu):
        for b in range(nmu):
            lane_store(D22b, a, b, lane_load(Sb, a, b, lane_t))
    matmul_nt_lanes(Sb, AE, X1, nmu_t, lane_t)
    add_scaled_into_lanes(Fb, -0.25, X1, nmu_t, lane_t)
    matmul_tn_lanes(F, Sb, X1, nmu_t, lane_t)
    add_scaled_into_lanes(AEb, -0.25, X1, nmu_t, lane_t)
    #FA = F D11^-1: Fb += FAb D11^-T, D11ib += F^T FAb
    matmul_nt_lanes(FAb, D11inv, X1, nmu_t, lane_t)
    add_into_lanes(Fb, X1, nmu_t, lane_t)
    matmul_tn_lanes(F, FAb, X1, nmu_t, lane_t)
    add_into_lanes(D11ib, X1, nmu_t, lane_t)
    #AE = D11^-1 E: D11ib += AEb E^T, Eb += D11^-T AEb
    matmul_nt_lanes(AEb, E, X1, nmu_t, lane_t)
    add_into_lanes(D11ib, X1, nmu_t, lane_t)
    matmul_tn_lanes(D11inv, AEb, X1, nmu_t, lane_t)
    add_into_lanes(Eb, X1, nmu_t, lane_t)
    #D11^-1: D11b = -D11^-T D11ib D11^-T (into G12b, free now)
    D11b = G12b
    inverse_vjp_lanes(D11inv, D11ib, D11b, X1, nmu_t, lane_t)
    #D11 = I + E F / 12, D22 = I + F E / 12
    matmul_nt_lanes(D11b, F, X1, nmu_t, lane_t)
    add_scaled_into_lanes(Eb, 1.0/12.0, X1, nmu_t, lane_t)
    matmul_tn_lanes(E, D11b, X1, nmu_t, lane_t)
    add_scaled_into_lanes(Fb, 1.0/12.0, X1, nmu_t, lane_t)
    matmul_nt_lanes(D22b, E, X1, nmu_t, lane_t)
    add_scaled_into_lanes(Fb, 1.0/12.0, X1, nmu_t, lane_t)
    matmul_tn_lanes(F, D22b, X1, nmu_t, lane_t)
    add_scaled_into_lanes(Eb, 1.0/12.0, X1, nmu_t, lane_t)
    #E = -(Gp + Gm), F = Gm - Gp
    for a in range(nmu):
        for b in range(nmu):
            eb = lane_load(Eb, a, b, lane_t)
            fb = lane_load(Fb, a, b, lane_t)
            lane_store(Gpb, a, b, lane_mul(lane_splat(-1.0, lane_t), lane_add(eb, fb)))
            lane_store(Gmb, a, b, lane_sub(fb, eb))


##############################################################################################################
##############################################################################################################
#                                   DERIVATIVES OF THE ADDING OF THE LAYERS
##############################################################################################################
##############################################################################################################

@njit(fastmath=True, cache=True)
def add_layer_vjp(r1, t1, j1, A, R, T, J, Rb, Tb, Jb, r1b, t1b, j1b, W, nmu_t):
    '''
    Derivatives through add_layer: a layer (r1,t1,j1) added on top of a combination of layers (R,T,J)

        X = E - R r1, A = X^-1, B = t1 A, R' = r1 + B R t1, T' = B T, J' = B (R j1 + J) + j1

    (for a non-scattering layer, r1 = 0 and A = E, which gives the same derivatives).

    Inputs
    ______

    r1, t1(nmu,nmu), j1(nmu) :: Layer
    A(nmu,nmu) :: (E - R r1)^-1
    R, T(nmu,nmu), J(nmu) :: Combination of layers below (before adding)
    Rb, Tb(nmu,nmu), Jb(nmu) :: Derivatives with respect to R', T', J' (on input) and R, T, J (on output)
    W(8,nmu,nmu) :: Work arrays

    Outputs
    _______

    r1b, t1b(nmu,nmu), j1b(nmu) :: Derivatives with respect to the layer
    '''
    nmu = len(nmu_t)
    B, Y, Bb, Yb, Ab, X1, Rn, Tn = W[0], W[1], W[2], W[3], W[4], W[5], W[6], W[7]
    matmul_into(t1, A, B, nmu_t)
    matmul_into(B, R, Y, nmu_t)

    #R' = r1 + Y t1
    for a in range(nmu):
        for b in range(nmu):
            r1b[a, b] = Rb[a, b]
    matmul_nt_into(Rb, t1, Yb, nmu_t)
    matmul_tn_into(Y, Rb, t1b, nmu_t)
    #Y = B R
    matmul_nt_into(Yb, R, Bb, nmu_t)
    matmul_tn_into(B, Yb, Rn, nmu_t)
    #T' = B T
    matmul_nt_into(Tb, T, X1, nmu_t)
    for a in range(nmu):
        for b in range(nmu):
            Bb[a, b] += X1[a, b]
    matmul_tn_into(B, Tb, Tn, nmu_t)
    #J' = B v + j1, v = R j1 + J
    for a in range(nmu):
        v = J[a]
        for b in range(nmu):
            v += R[a, b] * j1[b]
        for c in range(nmu):
            Bb[c, a] += Jb[c] * v
    for a in range(nmu):
        s = 0.0
        for c in range(nmu):
            s += B[c, a] * Jb[c]
        X1[0, a] = s                                         #vb
    for a in range(nmu):
        s = Jb[a]
        for c in range(nmu):
            s += R[c, a] * X1[0, c]
        j1b[a] = s
        for b in range(nmu):
            Rn[a, b] += X1[0, a] * j1[b]
    for a in range(nmu):
        Jb[a] = X1[0, a]
    #B = t1 A
    matmul_nt_into(Bb, A, X1, nmu_t)
    for a in range(nmu):
        for b in range(nmu):
            t1b[a, b] += X1[a, b]
    matmul_tn_into(t1, Bb, Ab, nmu_t)
    #A = X^-1, X = E - R r1
    inverse_vjp_into(A, Ab, Yb, X1, nmu_t)                   #Yb = Xb
    matmul_nt_into(Yb, r1, X1, nmu_t)
    for a in range(nmu):
        for b in range(nmu):
            Rb[a, b] = Rn[a, b] - X1[a, b]
            Tb[a, b] = Tn[a, b]
    matmul_tn_into(R, Yb, X1, nmu_t)
    for a in range(nmu):
        for b in range(nmu):
            r1b[a, b] -= X1[a, b]

@njit(fastmath=True, cache=True)
def surface_radiance_vjp(R, T, J, rs, js, u0pl, ub, Rb, Tb, Jb, rsb, jsb, W, inv, nmu_t):
    '''
    Derivatives through the downward radiance above the surface (radiance_inside with the surface below,
    which has no transmission): I = H (T u0 + R js + J), H = (E - R rs)^-1

    Inputs
    ______

    R, T(nmu,nmu), J(nmu) :: Atmosphere seen from below
    rs(nmu,nmu), js(nmu) :: Surface reflection and source
    u0pl(nmu) :: Downward radiance at the top
    ub(nmu) :: Derivative with respect to I
    W(8,nmu,nmu), inv(nmu,2*nmu) :: Work arrays

    Outputs (added to)
    _______

    Rb, Tb(nmu,nmu), Jb(nmu), rsb(nmu,nmu), jsb(nmu) :: Derivatives
    '''
    nmu = len(nmu_t)
    X, H, Hb, Xb, tmp = W[0], W[1], W[2], W[3], W[4]
    matmul_into(R, rs, X, nmu_t)
    for a in range(nmu):
        for b in range(nmu):
            X[a, b] = (1.0 if a == b else 0.0) - X[a, b]
    invert_into(X, H, inv, nmu_t)
    x = W[6][0]
    xb = W[6][1]
    for a in range(nmu):
        s = J[a]
        for b in range(nmu):
            s += T[a, b] * u0pl[b] + R[a, b] * js[b]
        x[a] = s
    for a in range(nmu):
        s = 0.0
        for c in range(nmu):
            s += H[c, a] * ub[c]
        xb[a] = s
    for a in range(nmu):
        for b in range(nmu):
            Hb[a, b] = ub[a] * x[b]
            Tb[a, b] += xb[a] * u0pl[b]
            Rb[a, b] += xb[a] * js[b]
        Jb[a] += xb[a]
        s = 0.0
        for c in range(nmu):
            s += R[c, a] * xb[c]
        jsb[a] += s
    inverse_vjp_into(H, Hb, Xb, tmp, nmu_t)
    matmul_nt_into(Xb, rs, tmp, nmu_t)
    for a in range(nmu):
        for b in range(nmu):
            Rb[a, b] -= tmp[a, b]
    matmul_tn_into(R, Xb, tmp, nmu_t)
    for a in range(nmu):
        for b in range(nmu):
            rsb[a, b] -= tmp[a, b]


##############################################################################################################
##############################################################################################################
#                                  CALCULATION OF ONE SPECTRUM ROW WITH DERIVATIVES
##############################################################################################################
##############################################################################################################

#Tape and work arrays of one spectrum row (one g-ordinate and wavelength) and Fourier term
#   Layers (in the order they are added): RL, TL (nlay,nmu,nmu), JL (nlay,nmu) :: R, T, J used in the adding;
#     TYPE (nlay) :: 0 no opacity, 1 non-scattering, 2 scattering;  PATH (nlay) :: calculated by doubling
#     GPP, GPM (nlay,nmu,nmu), NN, TAU0, OMEGA, BC, G (nlay) :: doubling set-up (G = TAU0/tau)
#     ZP, ZM (nlay,nmu,nmu) :: scattering-weighted phase matrices;  SSC (nlay) :: scattering optical depth
#     order (nlay) :: layers calculated by doubling, sorted by NN;  BATCH, LANE (nlay) :: their position in the tape
#   Doubling tape (per group of LANES layers): TPR, TPT (nbatch,nmu,nmu,LANES) :: initial layer R0, T0
#     TPP (nbatch,16,nmu,nmu,LANES), TPPHI (nbatch,2,nmu,nmu,LANES) :: Pade intermediates, Phi12 and Phi21
#     TDR, TDT, TDA (nbatch,nnmax,nmu,nmu,LANES), TDJ (nbatch,nnmax,nmu,LANES) :: R, T, (E-RR)^-1, J before
#     each doubling;  NMAX (nbatch) :: number of doublings of each group
#   Path results: RP, TP (nlay,nmu,nmu), JP (nlay,nmu) :: R, T, J from the doubling (equal to RL, TL, JL for
#     scattering layers)
#   Adding tape: SR, ST (nlay,nmu,nmu), SJ (nlay,nmu), SA (nlay,nmu,nmu) :: combination below each layer, and A
#Types of layer in the tape (RowTape.TYPE)
LAYER_EMPTY = 0          #No optical depth (R = 0, T = I, J = 0)
LAYER_CLEAR = 1          #No scattering (calculated as layer_non_scattering)
LAYER_SCATTERING = 2     #With scattering (doubling of an initial layer)

RowTape = namedtuple('RowTape', ['RL', 'TL', 'JL', 'TYPE', 'PATH', 'GPP', 'GPM', 'NN', 'TAU0', 'OMEGA', 'BC', 'G',
                                 'ZP', 'ZM', 'SSC', 'order', 'BATCH', 'LANE',
                                 'TPR', 'TPT', 'TPP', 'TPPHI', 'TDR', 'TDT', 'TDA', 'TDJ', 'NMAX',
                                 'RP', 'TP', 'JP', 'SR', 'ST', 'SJ', 'SA'])

@njit(cache=True)
def allocate_row_tape(nmu, nlay, nnmax, L):
    nbatch = (nlay + L - 1) // L
    return RowTape(np.zeros((nlay, nmu, nmu)), np.zeros((nlay, nmu, nmu)), np.zeros((nlay, nmu)),
                   np.zeros(nlay, dtype=np.int64), np.zeros(nlay, dtype=np.bool_),
                   np.zeros((nlay, nmu, nmu)), np.zeros((nlay, nmu, nmu)), np.zeros(nlay, dtype=np.int64),
                   np.zeros(nlay), np.zeros(nlay), np.zeros(nlay), np.zeros(nlay),
                   np.zeros((nlay, nmu, nmu)), np.zeros((nlay, nmu, nmu)), np.zeros(nlay),
                   np.zeros(nlay, dtype=np.int64), np.zeros(nlay, dtype=np.int64), np.zeros(nlay, dtype=np.int64),
                   np.zeros((nbatch, nmu, nmu, L)), np.zeros((nbatch, nmu, nmu, L)),
                   np.zeros((nbatch, 16, nmu, nmu, L)), np.zeros((nbatch, 2, nmu, nmu, L)),
                   np.zeros((nbatch, nnmax, nmu, nmu, L)), np.zeros((nbatch, nnmax, nmu, nmu, L)),
                   np.zeros((nbatch, nnmax, nmu, nmu, L)), np.zeros((nbatch, nnmax, nmu, L)),
                   np.zeros(nbatch, dtype=np.int64),
                   np.zeros((nlay, nmu, nmu)), np.zeros((nlay, nmu, nmu)), np.zeros((nlay, nmu)),
                   np.zeros((nlay, nmu, nmu)), np.zeros((nlay, nmu, nmu)), np.zeros((nlay, nmu)),
                   np.zeros((nlay, nmu, nmu)))

@njit(fastmath=True, cache=True)
def layers_forward(ic, ig, iwave, mu, wtmu, bnu, taus, tauray, tauclscat, idouble, theta, clear_derivatives,
                   lookdown, pw, PPLR, PMIR, tp, lw, pplpl, pplmi, nmu_t, lane_t):
    '''
    R, T, J of all layers for Fourier term ic (as layer_matrices of the core, in the natural variables), with
    the tape of the doublings

    Outputs
    _______

    tp :: Row tape (layers set-up, R, T, J and the doubling tape)
    nnmax_needed :: Largest number of doublings (if it exceeds the tape, nothing is calculated and the tape must
                    be enlarged)
    '''
    nmu = len(nmu_t)
    L = len(lane_t)
    nlay = taus.shape[2]
    ncont = pw.PPL.shape[0]
    nnmax_tape = tp.TDR.shape[1]
    npath = 0
    nnmax_needed = 0
    for l in range(nlay):
        k = l if lookdown else nlay - 1 - l
        taut = taus[iwave, ig, k]
        bc = bnu[iwave, k]
        taur = tauray[iwave, k]
        ssc = taur
        for icont in range(ncont):
            ssc += tauclscat[iwave, k, icont]
        tp.SSC[l] = ssc
        tp.BC[l] = bc
        tp.PATH[l] = False

        #Scattering-weighted phase matrices Z = tau_R P_R + sum_j tau_C,j P_j
        for a in range(nmu):
            for b in range(nmu):
                tp.ZP[l, a, b] = taur * PPLR[ic, a, b]
                tp.ZM[l, a, b] = taur * PMIR[ic, a, b]
        for icont in range(ncont):
            tc = tauclscat[iwave, k, icont]
            for a in range(nmu):
                for b in range(nmu):
                    tp.ZP[l, a, b] += tc * pw.PPL[icont, ic, a, b]
                    tp.ZM[l, a, b] += tc * pw.PMI[icont, ic, a, b]

        if taut == 0.0:
            tp.TYPE[l] = LAYER_EMPTY
            for a in range(nmu):
                for b in range(nmu):
                    tp.RL[l, a, b] = 0.0
                    tp.TL[l, a, b] = 1.0 if a == b else 0.0
                tp.JL[l, a] = 0.0
            continue

        omega = min(ssc / taut, 1.0)
        if ssc == 0.0:
            tp.TYPE[l] = LAYER_CLEAR
            layer_non_scattering(mu, taut, bc, tp.RL[l], tp.TL[l], tp.JL[l], nmu_t)
            if not clear_derivatives:
                continue
        else:
            tp.TYPE[l] = LAYER_SCATTERING

        #Doubling set-up (also for clear layers, for the derivatives with respect to scattering)
        tp.PATH[l] = True
        if ssc > 0.0:
            for a in range(nmu):
                for b in range(nmu):
                    pplpl[a, b] = tp.ZP[l, a, b] / ssc
                    pplmi[a, b] = tp.ZM[l, a, b] / ssc
        else:
            for a in range(nmu):
                for b in range(nmu):
                    pplpl[a, b] = 0.0
                    pplmi[a, b] = 0.0
        gamma_matrices(ic, mu, wtmu, pplpl, pplmi, omega, tp.GPP[l], tp.GPM[l], nmu_t)
        if idouble == IDOUBLE_PADE:
            nn, tau0 = doublings_pade(taut, tp.GPP[l], tp.GPM[l], theta, nmu_t)
        else:
            nn, tau0 = doublings_first_order(taut)
        tp.NN[l] = nn
        tp.TAU0[l] = tau0
        tp.G[l] = tau0 / taut
        tp.OMEGA[l] = omega
        nnmax_needed = max(nnmax_needed, nn)
        i = npath
        while i > 0 and tp.NN[tp.order[i-1]] > nn:
            tp.order[i] = tp.order[i-1]
            i -= 1
        tp.order[i] = l
        npath += 1

    if nnmax_needed > nnmax_tape:
        return nnmax_needed

    #Doubling of the layers in groups of LANES, with the tape
    for ib in range(0, npath, L):
        batch = ib // L
        nb = min(L, npath - ib)
        nmax = 0
        for la in range(L):
            l = tp.order[ib + min(la, nb-1)]
            if la < nb:
                tp.BATCH[l] = batch
                tp.LANE[l] = la
            lw.tau0[la] = tp.TAU0[l]
            lw.omega[la] = tp.OMEGA[l]
            lw.bc[la] = tp.BC[l]
            for a in range(nmu):
                for b in range(nmu):
                    lw.gpp[a, b, la] = tp.GPP[l, a, b]
                    lw.gpm[a, b, la] = tp.GPM[l, a, b]
            nmax = max(nmax, tp.NN[l])
        tp.NMAX[batch] = nmax

        if idouble == IDOUBLE_PADE:
            initial_layer_pade(lw.tau0, lw.gpp, lw.gpm, lw.r, lw.t, lw.P, lw.A, lw.B, lw.C, lw.D, lw.work,
                               nmu_t, lane_t)
            tp.TPP[batch, :, :, :, :] = lw.P
            tp.TPPHI[batch, 0, :, :, :] = lw.B
            tp.TPPHI[batch, 1, :, :, :] = lw.C
            icd = 1
        else:
            initial_layer_first_order(ic, mu, lw.tau0, lw.omega, lw.bc, lw.gpp, lw.gpm, lw.r, lw.t, lw.j,
                                      nmu_t, lane_t)
            icd = ic
        tp.TPR[batch, :, :, :] = lw.r
        tp.TPT[batch, :, :, :] = lw.t

        for n in range(nmax):
            for la in range(L):
                lw.mask[la] = 1.0 if tp.NN[tp.order[ib + min(la, nb-1)]] > n else 0.0
            tp.TDR[batch, n, :, :, :] = lw.r
            tp.TDT[batch, n, :, :, :] = lw.t
            tp.TDJ[batch, n, :, :] = lw.j
            double_layers(icd, lw.mask, lw.r, lw.t, lw.j, lw.A, lw.B, lw.C, lw.D, lw.work, lw.v1, lw.v2,
                          nmu_t, lane_t)
            tp.TDA[batch, n, :, :, :] = lw.A

        for la in range(nb):
            l = tp.order[ib + la]
            for a in range(nmu):
                for b in range(nmu):
                    tp.RP[l, a, b] = lw.r[a, b, la]
                    tp.TP[l, a, b] = lw.t[a, b, la]
                if idouble == IDOUBLE_PADE:
                    if ic == 0:
                        s = 1.0
                        for b in range(nmu):
                            s -= lw.r[a, b, la] + lw.t[a, b, la]
                        tp.JP[l, a] = s * lw.bc[la]
                    else:
                        tp.JP[l, a] = 0.0
                else:
                    tp.JP[l, a] = lw.j[a, la]
            if tp.TYPE[l] == LAYER_SCATTERING:
                for a in range(nmu):
                    for b in range(nmu):
                        tp.RL[l, a, b] = tp.RP[l, a, b]
                        tp.TL[l, a, b] = tp.TP[l, a, b]
                    tp.JL[l, a] = tp.JP[l, a]
    return nnmax_needed

@njit(fastmath=True, cache=True)
def layers_backward(ic, idouble, mu, wtmu, ncont, PPLR, PMIR, pw, iwave, tauclscat, nlay, lookdown,
                    tp, lw, aw, RLb, TLb, JLb, taub, rayb, clb, bbb, phb, nmu_t, lane_t):
    '''
    Derivatives through the layer calculations of Fourier term ic: from the derivatives with respect to the R, T,
    J of each layer (RLb, TLb, JLb, in the order they are added) to those with respect to the natural variables
    of the layers (added to taub, rayb, clb, bbb, indexed by atmospheric layer) and to the phase matrices of the
    aerosol populations (added to phb[icont,ic,0:2]).
    '''
    nmu = len(nmu_t)
    L = len(lane_t)
    c = np.pi * (2.0 if ic == 0 else 1.0)

    #Layers without opacity and non-scattering layers: T = exp(-tau/mu), J = B (1 - T)
    for l in range(nlay):
        k = l if lookdown else nlay - 1 - l
        if tp.TYPE[l] < 2:
            for a in range(nmu):
                ta = tp.TL[l, a, a]
                taub[k] += (TLb[l, a, a] - tp.BC[l] * JLb[l, a]) * (-ta / mu[a])
                bbb[k] += JLb[l, a] * (1.0 - ta)

    #Layers calculated by doubling, in their groups
    npath = 0
    for l in range(nlay):
        if tp.PATH[l]:
            npath += 1
    for ib in range(0, npath, L):
        batch = ib // L
        nb = min(L, npath - ib)
        for la in range(L):
            l = tp.order[ib + min(la, nb-1)]
            use = la < nb
            for a in range(nmu):
                for b in range(nmu):
                    aw.rb[a, b, la] = RLb[l, a, b] if use else 0.0
                    aw.tb[a, b, la] = TLb[l, a, b] if use else 0.0
                aw.jb[a, la] = JLb[l, a] if use else 0.0
            lw.bc[la] = tp.BC[l]

        #Pade: J = (E - R - T) 1 B
        if idouble == IDOUBLE_PADE:
            for la in range(nb):
                l = tp.order[ib + la]
                if ic == 0:
                    for a in range(nmu):
                        s = 1.0
                        for b in range(nmu):
                            s -= tp.RP[l, a, b] + tp.TP[l, a, b]
                            aw.rb[a, b, la] -= aw.jb[a, la] * tp.BC[l]
                            aw.tb[a, b, la] -= aw.jb[a, la] * tp.BC[l]
                        if tp.TYPE[l] == LAYER_SCATTERING:
                            k = l if lookdown else nlay - 1 - l
                            bbb[k] += aw.jb[a, la] * s
                for a in range(nmu):
                    aw.jb[a, la] = 0.0
            icd = 1
        else:
            icd = ic

        #Doublings, in reverse
        for n in range(tp.NMAX[batch] - 1, -1, -1):
            for la in range(L):
                aw.mask[la] = 1.0 if tp.NN[tp.order[ib + min(la, nb-1)]] > n else 0.0
            double_layers_vjp(icd, aw.mask, tp.TDR[batch, n], tp.TDT[batch, n], tp.TDJ[batch, n],
                              tp.TDA[batch, n], aw, nmu_t, lane_t)

        #Initial layer: derivatives with respect to Gp = tau0 Gamma++ and Gm = tau0 Gamma+- (in aw.B, aw.C)
        Gpb = aw.B
        Gmb = aw.C
        if idouble == IDOUBLE_PADE:
            initial_layer_pade_vjp(tp.TPP[batch], tp.TPPHI[batch, 0], tp.TPPHI[batch, 1], tp.TPR[batch], aw,
                                   Gpb, Gmb, nmu_t, lane_t)
        else:
            for a in range(nmu):
                for b in range(nmu):
                    lane_store(Gpb, a, b, lane_mul(lane_splat(-1.0, lane_t), lane_load(aw.tb, a, b, lane_t)))
                    lane_store(Gmb, a, b, lane_load(aw.rb, a, b, lane_t))

        #Gp = g (tau E - c Z+ W) / mu, Gm = g c Z- W / mu, J0 = g (tau - Ssc) B / mu (first-order, ic = 0)
        for la in range(nb):
            l = tp.order[ib + la]
            k = l if lookdown else nlay - 1 - l
            g = tp.G[l]
            zpb = aw.X1[:, :, la]
            zmb = aw.X2[:, :, la]
            dtau = 0.0
            for a in range(nmu):
                dtau += g * Gpb[a, a, la] / mu[a]
                for b in range(nmu):
                    zpb[a, b] = -g * c * Gpb[a, b, la] * wtmu[b] / mu[a]
                    zmb[a, b] = g * c * Gmb[a, b, la] * wtmu[b] / mu[a]
            dssc = 0.0
            if idouble != 1 and ic == 0:
                q = 0.0
                for a in range(nmu):
                    q += g * aw.jb[a, la] / mu[a]
                taut = tp.TAU0[l] / g
                dtau += q * tp.BC[l]
                dssc = -q * tp.BC[l]
                if tp.TYPE[l] == LAYER_SCATTERING:
                    bbb[k] += q * (taut - tp.SSC[l])
            if tp.TYPE[l] == LAYER_SCATTERING:
                taub[k] += dtau

            #Z = tau_R P_R + sum_j tau_C,j P_j, Ssc = tau_R + sum_j tau_C,j
            s = dssc
            for a in range(nmu):
                for b in range(nmu):
                    s += zpb[a, b] * PPLR[ic, a, b] + zmb[a, b] * PMIR[ic, a, b]
            rayb[k] += s
            for icont in range(ncont):
                s = dssc
                tc = tauclscat[iwave, k, icont]
                for a in range(nmu):
                    for b in range(nmu):
                        s += zpb[a, b] * pw.PPL[icont, ic, a, b] + zmb[a, b] * pw.PMI[icont, ic, a, b]
                        phb[icont, ic, 0, a, b] += tc * zpb[a, b]
                        phb[icont, ic, 1, a, b] += tc * zmb[a, b]
                clb[k, icont] += s

@njit(fastmath=True, cache=True)
def spectrum_row_adjoint(ig, iwave, mu, wtmu, xfac, radg, sol_angs, emiss_angs, solar, aphis, lowbc, brdf_matrix,
                         nf, bnu, taus, tauray, tauclscat, lookdown, idouble, theta, clear_derivatives, wphi,
                         gw, combine, pw, PPLR, PMIR, rad, dtau, dray, dcl, dbb, drg, dbrdf, dph,
                         ws, lw, aw, tp, rw, nmu_t, lane_t):
    '''
    Radiance in all geometries for one g-ordinate and wavelength (as spectrum_row of the core), and its
    derivatives with respect to the layer variables, the ground radiance, the surface reflection matrix and the
    phase matrices of the aerosol populations.

    Inputs
    ______

    gw(ngeom), combine :: If combine, the derivatives are those of sum_ip gw[ip] rad[ip] (one output); otherwise
                          those of each rad[ip] (ngeom outputs)
    tp, rw :: Row tape and row work arrays (rw: R, T, J, rs, ts, js, u0pl, utmi, umi, pplpl, pplmi, derivative
              arrays)
    (other inputs as scloud11wave_adjoint, with mu and wtmu in decreasing order of mu)

    Outputs
    _______

    rad(ngeom) :: Radiance in each geometry
    dtau, dray, dbb(nout,nlay), dcl(nout,nlay,ncont), drg(nout,nmu), dbrdf(nout,nmu,nmu,nf+1),
    dph(nout,ncont,nf+1,2,nmu,nmu) :: Derivatives (added to)
    nnmax_needed :: 0, or the number of doublings for which the tape must be enlarged (nothing calculated)
    '''
    nmu = len(nmu_t)
    nlay = taus.shape[2]
    ngeom = len(emiss_angs)
    ncont = pw.PPL.shape[0]
    nout = 1 if combine else ngeom
    (R, T, J, rs, ts, js, u0pl, utmi, umi, pplpl, pplmi, Rb, Tb, Jb, rsb, jsb, RLb, TLb, JLb, W,
     seedR, seedT, seedJ, seedU, seedRS, seedJS, ub, active, conv1, coef) = rw

    for ip in range(ngeom):
        rad[ip] = 0.0
        active[ip] = True
        conv1[ip] = False

    for ic in range(nf+1):
        nactive = 0
        for ip in range(ngeom):
            if active[ip]:
                nactive += 1
        if nactive == 0:
            break

        if ic >= pw.nterms[0]:
            phase_matrices_fourier_term(ic, wphi, wtmu, pw, nmu_t)

        #Forward: layers (with the doubling tape), surface, adding (with its tape)
        nneeded = layers_forward(ic, ig, iwave, mu, wtmu, bnu, taus, tauray, tauclscat, idouble, theta,
                                 clear_derivatives, lookdown, pw, PPLR, PMIR, tp, lw, pplpl, pplmi, nmu_t, lane_t)
        if nneeded > tp.TDR.shape[1]:
            return nneeded

        surface_defined = False
        if lowbc > 0:
            for a in range(nmu):
                js[a] = radg[iwave, a]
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
                    J[a] = tp.JL[l, a]
                    for b in range(nmu):
                        R[a, b] = tp.RL[l, a, b]
                        T[a, b] = tp.TL[l, a, b]
            else:
                for a in range(nmu):
                    tp.SJ[l, a] = J[a]
                    for b in range(nmu):
                        tp.SR[l, a, b] = R[a, b]
                        tp.ST[l, a, b] = T[a, b]
                add_layer(tp.RL[l], tp.TL[l], tp.JL[l], 1 if tp.TYPE[l] == LAYER_SCATTERING else 0, R, T, J, ws.A, ws.B, ws.C,
                          ws.D, ws.inv, ws.v1, ws.v2, nmu_t)
                #(E - R r1)^-1 of this step, left in ws.A by add_layer (E for a non-scattering layer)
                for a in range(nmu):
                    for b in range(nmu):
                        if tp.TYPE[l] == LAYER_SCATTERING:
                            tp.SA[l, a, b] = ws.A[a, b]
                        else:
                            tp.SA[l, a, b] = 1.0 if a == b else 0.0
        if ic != 0:
            for a in range(nmu):
                J[a] = 0.0

        #Read-out and the seeds of the derivatives of each output
        for o in range(nout):
            for a in range(nmu):
                seedJ[o, a] = 0.0
                seedU[o, a] = 0.0
                seedJS[o, a] = 0.0
                for b in range(nmu):
                    seedR[o, a, b] = 0.0
                    seedT[o, a, b] = 0.0
                    seedRS[o, a, b] = 0.0
        for ip in range(ngeom):
            if not active[ip]:
                continue
            o = 0 if combine else ip
            wgt = gw[ip] if combine else 1.0

            emiss_ang = emiss_angs[ip]
            if emiss_ang > 90.0:
                emiss_ang = 180.0 - emiss_ang
            sunlit, isol, iemm, t, u = angle_quadrature(sol_angs[ip], emiss_ang, mu)
            sol = solar[iwave] if sunlit else 0.0
            cfac = np.cos(ic * aphis[ip] * np.pi / 180.0)
            if ic > 0:
                cfac *= 2.0
            for a in range(nmu):
                u0pl[a] = 0.0
                utmi[a] = radg[iwave, a] if ic == 0 else 0.0

            drad = 0.0
            for i0 in range(2):
                imu0 = isol + i0
                s0 = sol / (2.0 * np.pi * wtmu[imu0])
                u0pl[imu0] = s0
                if lookdown:
                    matvec_into(T, utmi, umi, nmu_t)
                    for a in range(nmu):
                        umi[a] += R[a, imu0] * s0 + J[a]
                elif lowbc == 0:
                    matvec_into(R, utmi, umi, nmu_t)
                    for a in range(nmu):
                        umi[a] += T[a, imu0] * s0 + J[a]
                else:
                    #Downward radiance above the surface (no surface transmission): H (T u0 + R js + J)
                    matmul_into(R, rs, W[0], nmu_t)
                    for a in range(nmu):
                        for b in range(nmu):
                            W[0][a, b] = (1.0 if a == b else 0.0) - W[0][a, b]
                    invert_into(W[0], W[1], ws.inv, nmu_t)
                    for a in range(nmu):
                        s = J[a] + T[a, imu0] * s0
                        for b in range(nmu):
                            s += R[a, b] * js[b]
                        W[3][0, a] = s
                    matvec_into(W[1], W[3][0], umi, nmu_t)
                for i1 in range(2):
                    imu = iemm + i1
                    wb = (u if i0 == 1 else 1.0 - u) * (t if i1 == 1 else 1.0 - t)
                    drad += wb * umi[imu]
                    #Seeds of the derivatives
                    wseed = wgt * cfac * wb
                    if lookdown:
                        seedR[o, imu, imu0] += wseed * s0
                        for b in range(nmu):
                            seedT[o, imu, b] += wseed * utmi[b]
                            seedU[o, b] += wseed * T[imu, b]
                        seedJ[o, imu] += wseed
                    elif lowbc == 0:
                        seedT[o, imu, imu0] += wseed * s0
                        for b in range(nmu):
                            seedR[o, imu, b] += wseed * utmi[b]
                            seedU[o, b] += wseed * R[imu, b]
                        seedJ[o, imu] += wseed
                    else:
                        for a in range(nmu):
                            ub[a] = 0.0
                        ub[imu] = wseed
                        surface_radiance_vjp(R, T, J, rs, js, u0pl, ub, seedR[o], seedT[o], seedJ[o], seedRS[o],
                                             seedJS[o], W, ws.inv, nmu_t)
                u0pl[imu0] = 0.0
            drad *= cfac

            rad[ip] += drad
            conv = abs(drad / rad[ip])
            if conv < FOURIER_TOLERANCE and conv1[ip]:
                active[ip] = False
            conv1[ip] = conv < FOURIER_TOLERANCE

        #Backward sweep for each output
        for o in range(nout):
            for a in range(nmu):
                Jb[a] = 0.0 if ic != 0 else seedJ[o, a]
                for b in range(nmu):
                    Rb[a, b] = seedR[o, a, b]
                    Tb[a, b] = seedT[o, a, b]
                    rsb[a, b] = seedRS[o, a, b]
                jsb[a] = seedJS[o, a]
            #The ground radiance seen from the top (utmi) only enters at ic = 0
            if ic == 0:
                for a in range(nmu):
                    drg[o, a] += seedU[o, a]

            #Adding, in reverse
            for l in range(nlay-1, -1, -1):
                if l == 0 and not surface_defined:
                    for a in range(nmu):
                        JLb[l, a] = Jb[a]
                        for b in range(nmu):
                            RLb[l, a, b] = Rb[a, b]
                            TLb[l, a, b] = Tb[a, b]
                else:
                    add_layer_vjp(tp.RL[l], tp.TL[l], tp.JL[l], tp.SA[l], tp.SR[l], tp.ST[l], tp.SJ[l],
                                  Rb, Tb, Jb, RLb[l], TLb[l], JLb[l], W, nmu_t)
            if surface_defined:
                for a in range(nmu):
                    for b in range(nmu):
                        rsb[a, b] += Rb[a, b]
                    jsb[a] += Jb[a]
            if lowbc > 0:
                for a in range(nmu):
                    drg[o, a] += jsb[a]
                    for b in range(nmu):
                        dbrdf[o, a, b, ic] += rsb[a, b] * 2.0 * np.pi * mu[b] * wtmu[b] * xfac

            #Layers
            layers_backward(ic, idouble, mu, wtmu, ncont, PPLR, PMIR, pw, iwave, tauclscat, nlay, lookdown,
                            tp, lw, aw, RLb, TLb, JLb, dtau[o], dray[o], dcl[o], dbb[o], dph[o], nmu_t, lane_t)
    return 0


#Work arrays of the adjoint of one row (wavelength, g-ordinate). Names ending in b are derivatives of the radiance
#("bar"); seed* are the derivatives of the outputs with respect to the matrices of the top of the atmosphere
RowAdjointWork = namedtuple('RowAdjointWork', [
    'R', 'T', 'J',                      #(nmu,nmu), (nmu,nmu), (nmu) matrices of the atmosphere being added
    'rs', 'ts', 'js',                   #Surface matrices
    'u0pl', 'utmi', 'umi',              #(nmu) radiances in the read-out
    'pplpl', 'pplmi',                   #(nmu,nmu) Rayleigh phase matrices of the Fourier term
    'Rb', 'Tb', 'Jb', 'rsb', 'jsb',     #Derivatives with respect to R, T, J and the surface matrices
    'RLb', 'TLb', 'JLb',                #(nlay,...) derivatives with respect to the matrices of each layer
    'W',                                #(8,nmu,nmu) work matrices
    'seedR', 'seedT', 'seedJ', 'seedU', 'seedRS', 'seedJS',   #(nout,...) derivatives of each output
    'ub',                               #(nmu)
    'active', 'conv1',                  #(ngeom) geometries still converging in the Fourier expansion
    'coef',                             #(1)
])


@njit(cache=True)
def allocate_row_adjoint_work(nmu, nlay, ngeom, nout):
    def m():
        return np.zeros((nmu, nmu))
    def v():
        return np.zeros(nmu)
    return RowAdjointWork(
        R=m(), T=m(), J=v(), rs=m(), ts=m(), js=v(), u0pl=v(), utmi=v(), umi=v(), pplpl=m(), pplmi=m(),
        Rb=m(), Tb=m(), Jb=v(), rsb=m(), jsb=v(),
        RLb=np.zeros((nlay, nmu, nmu)), TLb=np.zeros((nlay, nmu, nmu)), JLb=np.zeros((nlay, nmu)),
        W=np.zeros((8, nmu, nmu)),
        seedR=np.zeros((nout, nmu, nmu)), seedT=np.zeros((nout, nmu, nmu)), seedJ=np.zeros((nout, nmu)),
        seedU=np.zeros((nout, nmu)), seedRS=np.zeros((nout, nmu, nmu)), seedJS=np.zeros((nout, nmu)),
        ub=v(), active=np.zeros(ngeom, dtype=np.bool_), conv1=np.zeros(ngeom, dtype=np.bool_), coef=np.zeros(1))

@njit(fastmath=True, cache=True, nogil=True)
def adjoint_wavelengths(iw0, iw1, istep, phasarr, radg, sol_angs, emiss_angs, solar, aphis, lowbc, brdf_matrix,
                        mu, wtmu, nf, bnu, taus, tauray, tauclscat, imie, delg, idouble, theta, clear_derivatives,
                        gw, combine, shared_grid, jx, dx, dxx, cpl, cmi, wphi, PPLR, PMIR,
                        rad, dtau, dray, dcl, dbb, drg, dbrdf, dph, nmu_t, lane_t):
    '''
    Radiance and derivatives for the wavelengths iw0, iw0+istep, ... (< iw1) and all g-ordinates (outputs as
    scloud11wave_adjoint, written for these wavelengths only). The GIL is released, so calls for different groups
    of wavelengths can run in parallel threads.
    '''
    nmu = len(nmu_t)
    L = len(lane_t)
    ncont = phasarr.shape[0]
    ng = taus.shape[1]
    nlay = taus.shape[2]
    ngeom = len(emiss_angs)
    nphi = wphi.shape[1] - 1
    nout = 1 if combine else ngeom
    xfac = 0.5 / np.sum(mu * wtmu)
    lookdown = emiss_angs[0] < 90.0

    ws = allocate_matrix_work(nmu)
    lw = allocate_lane_work(nmu, L)
    aw = allocate_adjoint_lane_work(nmu, L)
    pw = allocate_phase_work(ncont, nmu, nf, nphi)
    rw = allocate_row_adjoint_work(nmu, nlay, ngeom, nout)
    tp = allocate_row_tape(nmu, nlay, 24, L)
    radrow = np.zeros(ngeom)
    rtau = np.zeros((nout, nlay))
    rray = np.zeros((nout, nlay))
    rcl = np.zeros((nout, nlay, max(ncont, 1)))
    rbb = np.zeros((nout, nlay))
    rrg = np.zeros((nout, nmu))
    rbrdf = np.zeros((nout, nmu, nmu, nf+1))
    rph = np.zeros((nout, max(ncont, 1), nf+1, 2, nmu, nmu))

    for iwave in range(iw0, iw1, istep):
        phase_functions_wavelength(iwave, phasarr, imie, shared_grid, jx, dx, dxx, cpl, cmi, pw, nmu_t)
        for ig in range(ng):
            while True:
                rtau[:] = 0.0
                rray[:] = 0.0
                rcl[:] = 0.0
                rbb[:] = 0.0
                rrg[:] = 0.0
                rbrdf[:] = 0.0
                rph[:] = 0.0
                nneeded = spectrum_row_adjoint(ig, iwave, mu, wtmu, xfac, radg, sol_angs, emiss_angs, solar, aphis,
                                               lowbc, brdf_matrix, nf, bnu, taus, tauray, tauclscat, lookdown,
                                               idouble, theta, clear_derivatives, wphi, gw, combine, pw, PPLR, PMIR,
                                               radrow, rtau, rray, rcl, rbb, rrg, rbrdf, rph, ws, lw, aw, tp, rw,
                                               nmu_t, lane_t)
                if nneeded == 0:
                    break
                tp = allocate_row_tape(nmu, nlay, nneeded + 4, L)
            for ip in range(ngeom):
                rad[ip, ig, iwave] = radrow[ip]
            for o in range(nout):
                for l in range(nlay):
                    dtau[o, ig, iwave, l] = rtau[o, l]
                    dray[o, ig, iwave, l] = rray[o, l]
                    dbb[o, ig, iwave, l] = rbb[o, l]
                    for icont in range(ncont):
                        dcl[o, ig, iwave, l, icont] = rcl[o, l, icont]
                for a in range(nmu):
                    drg[o, ig, iwave, nmu-1-a] = rrg[o, a]       #input order of the quadrature points
                for a in range(nmu):
                    for b in range(nmu):
                        for ic in range(nf+1):
                            dbrdf[o, iwave, a, b, ic] += delg[ig] * rbrdf[o, a, b, ic]
                for icont in range(ncont):
                    for ic in range(nf+1):
                        for s in range(2):
                            for a in range(nmu):
                                for b in range(nmu):
                                    dph[o, iwave, icont, ic, s, a, b] += delg[ig] * rph[o, icont, ic, s, a, b]
    return pw.nfail[0]


##############################################################################################################
##############################################################################################################
#                                             MAIN FUNCTION
##############################################################################################################
##############################################################################################################

#Outputs of scloud11wave_adjoint (see its docstring): radiance and its derivatives with respect to the total optical
#depth, Rayleigh optical depth, aerosol scattering optical depths, Planck function, ground radiance, surface
#reflection matrix and phase matrices of each layer
AdjointResult = namedtuple('AdjointResult', ['rad', 'dtau', 'dray', 'dcl', 'dbb', 'drg', 'dbrdf', 'dph'])


def scloud11wave_adjoint(phasarr, radg, sol_angs, emiss_angs, solar, aphis, lowbc, brdf_matrix, mu1, wt1, nf,
                         vwaves, bnu, taus, tauray, tauclscat, nphi, iray, imie, delg,
                         idouble=DoublingStartLayerEnum.PADE, theta=PADE_THETA, clear_derivatives=True,
                         geom_weights=None, nthreads=1):
    """
    Spectrum with the adding-doubling method (as scloud11wave_core) and its derivatives with respect to the layer
    properties, calculated in reverse mode.

    Parameters
    ----------
    As scloud11wave_core, except:
    tauclscat(NWAVE,NLAY,NCONT):
        Scattering optical depth of each aerosol population in each layer (replaces omegas_s and lfrac: the single
        scattering albedo is (tauray + sum(tauclscat))/taus and lfrac is tauclscat/sum(tauclscat))
    delg(NG):
        Weights of the g-ordinates (for the derivatives that are summed over g)
    clear_derivatives:
        If True, the derivatives with respect to tauray and tauclscat are also calculated in layers without
        scattering (by the doubling method at zero scattering)
    geom_weights(NPATH):
        If given, the derivatives are those of sum_ip geom_weights[ip] * rad[ip] (one output, NOUT = 1), from one
        backward sweep; otherwise those of each geometry (NOUT = NPATH)

    Returns
    -------
    rad(NPATH,NG,NWAVE):
        Radiance (as scloud11wave_core)
    dtau(NOUT,NG,NWAVE,NLAY):
        Derivative with respect to taus
    dray(NOUT,NG,NWAVE,NLAY):
        Derivative with respect to tauray
    dcl(NOUT,NG,NWAVE,NLAY,NCONT):
        Derivative with respect to tauclscat
    dbb(NOUT,NG,NWAVE,NLAY):
        Derivative with respect to bnu
    drg(NOUT,NG,NWAVE,NMU):
        Derivative with respect to radg
    dbrdf(NOUT,NWAVE,NMU,NMU,NF+1):
        Derivative with respect to brdf_matrix, summed over g with the weights delg
    dph(NOUT,NWAVE,NCONT,NF+1,2,NMU,NMU):
        Derivative with respect to the normalised phase matrices of each aerosol population (P++ and P+-, in the
        order of decreasing mu used by the calculation), summed over g with the weights delg
    """

    emiss_angs = np.asarray(emiss_angs, dtype=float)
    if not (np.all(emiss_angs < 90) or np.all(emiss_angs > 90)):
        raise ValueError("Emission angles are a mix of values above and below 90 degrees.")

    nwave = len(vwaves)
    ng = taus.shape[1]
    nlay = taus.shape[2]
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
    combine = geom_weights is not None
    gw = np.ones(ngeom) if geom_weights is None else np.asarray(geom_weights, dtype=float)
    nout = 1 if combine else ngeom

    s = prepare_angular_inputs(phasarr, radg, mu1, wt1, nf, nphi, imie, iray, nmu_t)

    rad = np.zeros((ngeom, ng, nwave))
    dtau = np.zeros((nout, ng, nwave, nlay))
    dray = np.zeros((nout, ng, nwave, nlay))
    dcl = np.zeros((nout, ng, nwave, nlay, max(ncont, 1)))
    dbb = np.zeros((nout, ng, nwave, nlay))
    drg = np.zeros((nout, ng, nwave, nmu))
    dbrdf = np.zeros((nout, nwave, nmu, nmu, nf+1))
    dph = np.zeros((nout, nwave, max(ncont, 1), nf+1, 2, nmu, nmu))

    args = (s.phasarr, s.radg, np.asarray(sol_angs, dtype=float), emiss_angs, np.asarray(solar, dtype=float),
            np.asarray(aphis, dtype=float), lowbc, np.ascontiguousarray(brdf_matrix, dtype=float), s.mu, s.wtmu, nf,
            np.ascontiguousarray(bnu, dtype=float), np.ascontiguousarray(taus, dtype=float),
            np.ascontiguousarray(tauray, dtype=float), np.ascontiguousarray(tauclscat, dtype=float), imie,
            np.asarray(delg, dtype=float), idouble, float(theta), bool(clear_derivatives), gw, combine,
            s.shared_grid, s.jx, s.dx, s.dxx, s.cpl, s.cmi, s.wphi, s.PPLR, s.PMIR,
            rad, dtau, dray, dcl, dbb, drg, dbrdf, dph, nmu_t, lane_t)

    nfail = s.nfail + run_wavelength_groups(adjoint_wavelengths, nwave, nthreads, args)

    if nfail > 0:
        _lgr.warning(f'scloud11wave_adjoint :: Hansen normalisation of the phase matrices failed to converge {nfail} times; '
                     'those phase matrices were left uncorrected')

    return AdjointResult(rad, dtau, dray, dcl[..., :ncont], dbb, drg, dbrdf, dph[:, :, :ncont])


def phase_matrices(phasarr, mu1, wt1, nphi, nf, imie):
    """
    Normalised phase matrices of each aerosol population and Fourier term, as used by scloud11wave_core and in the
    same convention as the derivative dph of scloud11wave_adjoint (P++ and P+-, quadrature points in decreasing
    order of mu). A change of the phase functions dP contributes sum(dph * dP) to the change of the radiance.

    Parameters
    ----------
    phasarr(NCONT,NWAVE,2,NPHAS), mu1(NMU), wt1(NMU), nphi, nf, imie: as scloud11wave_core

    Returns
    -------
    P(NWAVE,NCONT,NF+1,2,NMU,NMU):
        Phase matrices
    """
    nmu = len(mu1)
    nmu_t = (0,) * nmu
    nf = int(nf)
    nphi = int(nphi)
    ncont, nwave = phasarr.shape[0], phasarr.shape[1]
    mu = np.asarray(mu1, dtype=float)[::-1].copy()
    wtmu = np.asarray(wt1, dtype=float)[::-1].copy()
    cpl, cmi = scattering_angle_grid(mu, nphi)
    wphi = azimuth_weights(nf, nphi)
    phasarr = np.ascontiguousarray(phasarr, dtype=float)
    jx = np.zeros((2, nmu, nmu, nphi+1), dtype=np.int64)
    dx = np.zeros((2, nmu, nmu, nphi+1))
    dxx = np.ones((2, nmu, nmu, nphi+1))
    pw = allocate_phase_work(ncont, nmu, nf, nphi)
    P = np.zeros((nwave, ncont, nf+1, 2, nmu, nmu))
    for iwave in range(nwave):
        phase_functions_wavelength(iwave, phasarr, int(imie), False, jx, dx, dxx, cpl, cmi, pw, nmu_t)
        for ic in range(nf+1):
            phase_matrices_fourier_term(ic, wphi, wtmu, pw, nmu_t)
        P[iwave, :, :, 0] = pw.PPL
        P[iwave, :, :, 1] = pw.PMI
    return P
