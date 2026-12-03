#!/usr/local/bin/python3
# -*- coding: utf-8 -*-
#
# archNEMESIS - Python implementation of the NEMESIS radiative transfer and retrieval code
# Mie_Scattering_Derivatives.py - Derivatives of the aerosol optical properties calculated with Mie theory.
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
Derivatives of the aerosol optical properties calculated by Scatter_0.makephase (Mie theory, ISCAT 1-4) and by
model 444, in forward mode.

    dmie_d          :: Scatter_0.dmie with the derivatives with respect to the size parameter and the real and imaginary
                       refractive index (each step of the recurrences carries its derivatives, so the derivatives are
                       those of the algorithm as written: same orders and cut-offs)
    miescat_d       :: Scatter_0.miescat (integration over the size distribution) with the derivatives with respect to
                       the refractive index and the parameters of the size distribution
    makephase_d     :: Scatter_0.makephase with the derivatives of KEXT, KSCA and the phase function (in the IMIE
                       representation) with respect to the refractive index at each wavelength and the size parameters
    model444_d      :: Model 444 (refractive index from the imaginary part at the nodes of the 444 file, with
                       Kramers-Kronig for the real part) with the derivatives with respect to its state vector

For IMIE = 0 the double Henyey-Greenstein parameters are fitted by subfithgm, whose iterations stop short of the
least-squares minimum, so its output is not the implicit function of the fit: its derivatives are calculated by
central differences of subfithgm itself (subfithgm_fd), which only involves the cheap fit and no Mie calculations.

dmie_d, miescat_d and makephase_d are copies of Scatter_0.dmie, Scatter_0.miescat and the preamble of
Scatter_0.makephase with the derivatives added, and their values must stay identical to those: a change in one must
be made in the other. With optical gradients, model 444
takes the optical properties from model444_d instead of Scatter_0.makephase.
"""

import numpy as np
from numpy.polynomial import legendre as L
from numba import njit

from archnemesis.enum import WaveUnitEnum

import archnemesis.cfg.logs as logging
_lgr = logging.getLogger(__name__)


##############################################################################################################
##############################################################################################################
#                                         MIE SCATTERING WITH DERIVATIVES
##############################################################################################################
##############################################################################################################

@njit(fastmath=True, error_model='numpy', cache=True)
def dmie_d(x, rfr, rfi, thetd):
    '''
    Scattering by a homogeneous sphere (as Scatter_0.dmie) and its derivatives with respect to the size parameter x
    and the refractive index m = rfr - i rfi

    Inputs
    ______

    x :: Size parameter (2 pi r / lambda)
    rfr, rfi :: Real and imaginary refractive index
    thetd(jx) :: Scattering angles (degrees, 0-90)

    Outputs
    _______

    qext, qscat, ctbrqs :: Extinction and scattering efficiencies and asymmetry term (as dmie; qext = -1 if dmie fails)
    eltrmx(4,jx,2) :: Elements of the scattering matrix (as dmie)
    dq(3,3) :: Rate of change of (qext, qscat, ctbrqs) with (x, rfr, rfi)
    deltrmx(3,4,jx,2) :: Rate of change of eltrmx with (x, rfr, rfi)
    '''
    jx = len(thetd)
    ncap = 30000
    eltrmx = np.zeros((4, jx, 2))
    deltr = np.zeros((3, 4, jx, 2))
    dq = np.zeros((3, 3))
    pi = np.zeros((3, jx))
    tau = np.zeros((3, jx))
    cstht = np.zeros(jx)
    si2tht = np.zeros(jx)
    rf = complex(rfr, -rfi)
    rrf = 1.0 / rf
    rx = 1.0 / x
    rrfx = rrf * rx
    #Derivatives of the inputs with respect to (x, rfr, rfi)
    drf = np.zeros(3, np.complex128)
    drf[1] = 1.0
    drf[2] = -1j
    drrf = np.zeros(3, np.complex128)
    drx = np.zeros(3)
    drx[0] = -rx * rx
    drrfx = np.zeros(3, np.complex128)
    for p in range(3):
        drrf[p] = -drf[p] * rrf * rrf
        drrfx[p] = drrf[p] * rx + rrf * drx[p]
    t0 = np.sqrt(x * x * (rfr * rfr + rfi * rfi))
    nmx1 = int(1.1 * t0)
    if not nmx1 < ncap - 1:
        return -1.0, 0.0, 0.0, eltrmx, dq, deltr
    nmx2 = int(t0)
    if not nmx1 > 150:
        nmx1 = 150
        nmx2 = 135

    #Downward recurrence of the logarithmic derivative (dmie's acap[n-1] is A[n])
    A = np.zeros(nmx1 + 2, np.complex128)
    dA = np.zeros((3, nmx1 + 2), np.complex128)
    for n in range(1, nmx1 + 1):
        nn = nmx1 - n + 1
        den = (nn + 1) * rrfx + A[nn + 1]
        A[nn] = (nn + 1) * rrfx - 1.0 / den
        for p in range(3):
            dden = (nn + 1) * drrfx[p] + dA[p, nn + 1]
            dA[p, nn] = (nn + 1) * drrfx[p] + dden / (den * den)
    for j in range(jx):
        th = abs(thetd[j])
        if th == 0.0:
            cstht[j] = 1.0
            si2tht[j] = 0.0
        elif th < 90.0:
            cstht[j] = np.cos(np.pi * th / 180.0)
            si2tht[j] = 1.0 - cstht[j] * cstht[j]
        elif th == 90.0:
            cstht[j] = 0.0
            si2tht[j] = 1.0
        else:
            return -1.0, 0.0, 0.0, eltrmx, dq, deltr
    for j in range(jx):
        pi[0, j] = 0.0
        pi[1, j] = 1.0
        tau[0, j] = 0.0
        tau[1, j] = cstht[j]

    #First term
    cx = np.cos(x)
    sx = np.sin(x)
    wm1 = complex(cx, -sx)
    wfn1 = complex(sx, cx)
    wfn2 = rx * wfn1 - wm1
    dwm1 = np.zeros(3, np.complex128)
    dwfn1 = np.zeros(3, np.complex128)
    dwfn2 = np.zeros(3, np.complex128)
    dwm1[0] = complex(-sx, -cx)
    dwfn1[0] = complex(cx, -sx)
    for p in range(3):
        dwfn2[p] = drx[p] * wfn1 + rx * dwfn1[p] - dwm1[p]
    tc1 = A[1] * rrf + rx
    tc2 = A[1] * rf + rx
    Da = tc1 * wfn2 - wfn1
    Db = tc2 * wfn2 - wfn1
    fna = (tc1 * wfn2.real - wfn1.real) / Da
    fnb = (tc2 * wfn2.real - wfn1.real) / Db
    dfna = np.zeros(3, np.complex128)
    dfnb = np.zeros(3, np.complex128)
    for p in range(3):
        dtc1 = dA[p, 1] * rrf + A[1] * drrf[p] + drx[p]
        dtc2 = dA[p, 1] * rf + A[1] * drf[p] + drx[p]
        dfna[p] = (dtc1 * wfn2.real + tc1 * dwfn2[p].real - dwfn1[p].real
                   - fna * (dtc1 * wfn2 + tc1 * dwfn2[p] - dwfn1[p])) / Da
        dfnb[p] = (dtc2 * wfn2.real + tc2 * dwfn2[p].real - dwfn1[p].real
                   - fnb * (dtc2 * wfn2 + tc2 * dwfn2[p] - dwfn1[p])) / Db
    fnap = fna
    fnbp = fnb
    dfnap = dfna.copy()
    dfnbp = dfnb.copy()
    tb = 1.5 * fna
    tc = 1.5 * fnb
    for j in range(jx):
        eltrmx[0, j, 0] = tb.real * pi[1, j] + tc.real * tau[1, j]
        eltrmx[1, j, 0] = tb.imag * pi[1, j] + tc.imag * tau[1, j]
        eltrmx[2, j, 0] = tc.real * pi[1, j] + tb.real * tau[1, j]
        eltrmx[3, j, 0] = tc.imag * pi[1, j] + tb.imag * tau[1, j]
        eltrmx[0, j, 1] = tb.real * pi[1, j] - tc.real * tau[1, j]
        eltrmx[1, j, 1] = tb.imag * pi[1, j] - tc.imag * tau[1, j]
        eltrmx[2, j, 1] = tc.real * pi[1, j] - tb.real * tau[1, j]
        eltrmx[3, j, 1] = tc.imag * pi[1, j] - tb.imag * tau[1, j]
        for p in range(3):
            dtb = 1.5 * dfna[p]
            dtc = 1.5 * dfnb[p]
            deltr[p, 0, j, 0] = dtb.real * pi[1, j] + dtc.real * tau[1, j]
            deltr[p, 1, j, 0] = dtb.imag * pi[1, j] + dtc.imag * tau[1, j]
            deltr[p, 2, j, 0] = dtc.real * pi[1, j] + dtb.real * tau[1, j]
            deltr[p, 3, j, 0] = dtc.imag * pi[1, j] + dtb.imag * tau[1, j]
            deltr[p, 0, j, 1] = dtb.real * pi[1, j] - dtc.real * tau[1, j]
            deltr[p, 1, j, 1] = dtb.imag * pi[1, j] - dtc.imag * tau[1, j]
            deltr[p, 2, j, 1] = dtc.real * pi[1, j] - dtb.real * tau[1, j]
            deltr[p, 3, j, 1] = dtc.imag * pi[1, j] - dtb.imag * tau[1, j]
    qext = 2.0 * (tb.real + tc.real)
    qscat = (tb.real ** 2 + tb.imag ** 2 + tc.real ** 2 + tc.imag ** 2) / 0.75
    ctbrqs = 0.0
    dqext = np.zeros(3)
    dqscat = np.zeros(3)
    dctb = np.zeros(3)
    for p in range(3):
        dtb = 1.5 * dfna[p]
        dtc = 1.5 * dfnb[p]
        dqext[p] = 2.0 * (dtb.real + dtc.real)
        dqscat[p] = 2.0 * (tb.real * dtb.real + tb.imag * dtb.imag + tc.real * dtc.real + tc.imag * dtc.imag) / 0.75

    #Higher orders
    n = 2
    while True:
        a0 = 2.0 * n - 1.0
        a1 = n - 1.0
        a2 = 2.0 * n + 1.0
        for j in range(jx):
            pi[2, j] = (a0 * pi[1, j] * cstht[j] - n * pi[0, j]) / a1
            tau[2, j] = cstht[j] * (pi[2, j] - pi[0, j]) - a0 * si2tht[j] * pi[1, j] + tau[0, j]
        wm1 = wfn1
        wfn1 = wfn2
        wfn2 = a0 * rx * wfn1 - wm1
        for p in range(3):
            dwm1[p] = dwfn1[p]
            dwfn1[p] = dwfn2[p]
            dwfn2[p] = a0 * (drx[p] * wfn1 + rx * dwfn1[p]) - dwm1[p]
        tc1 = A[n] * rrf + n * rx
        tc2 = A[n] * rf + n * rx
        Da = tc1 * wfn2 - wfn1
        Db = tc2 * wfn2 - wfn1
        fna = (tc1 * wfn2.real - wfn1.real) / Da
        fnb = (tc2 * wfn2.real - wfn1.real) / Db
        for p in range(3):
            dtc1 = dA[p, n] * rrf + A[n] * drrf[p] + n * drx[p]
            dtc2 = dA[p, n] * rf + A[n] * drf[p] + n * drx[p]
            dfna[p] = (dtc1 * wfn2.real + tc1 * dwfn2[p].real - dwfn1[p].real
                       - fna * (dtc1 * wfn2 + tc1 * dwfn2[p] - dwfn1[p])) / Da
            dfnb[p] = (dtc2 * wfn2.real + tc2 * dwfn2[p].real - dwfn1[p].real
                       - fnb * (dtc2 * wfn2 + tc2 * dwfn2[p] - dwfn1[p])) / Db
        c4 = float(n)
        c3 = a0 / (c4 * a1)
        c1 = a1 * (c4 + 1.0) / c4
        ctbrqs += c1 * (fnap.real * fna.real + fnap.imag * fna.imag + fnbp.real * fnb.real + fnbp.imag * fnb.imag) \
            + c3 * (fnap.real * fnbp.real + fnap.imag * fnbp.imag)
        qext += a2 * (fna.real + fnb.real)
        s3 = fna.real ** 2 + fnb.real ** 2 + fna.imag ** 2 + fnb.imag ** 2
        qscat += a2 * s3
        for p in range(3):
            dctb[p] += c1 * (dfnap[p].real * fna.real + fnap.real * dfna[p].real
                             + dfnap[p].imag * fna.imag + fnap.imag * dfna[p].imag
                             + dfnbp[p].real * fnb.real + fnbp.real * dfnb[p].real
                             + dfnbp[p].imag * fnb.imag + fnbp.imag * dfnb[p].imag) \
                + c3 * (dfnap[p].real * fnbp.real + fnap.real * dfnbp[p].real
                        + dfnap[p].imag * fnbp.imag + fnap.imag * dfnbp[p].imag)
            dqext[p] += a2 * (dfna[p].real + dfnb[p].real)
            dqscat[p] += a2 * 2.0 * (fna.real * dfna[p].real + fnb.real * dfnb[p].real
                                     + fna.imag * dfna[p].imag + fnb.imag * dfnb[p].imag)
        w = a2 / (n * (n + 1.0))
        even = (n // 2 * 2) == n
        for j in range(jx):
            p2 = pi[2, j]
            t2 = tau[2, j]
            eltrmx[0, j, 0] += w * (fna.real * p2 + fnb.real * t2)
            eltrmx[1, j, 0] += w * (fna.imag * p2 + fnb.imag * t2)
            eltrmx[2, j, 0] += w * (fnb.real * p2 + fna.real * t2)
            eltrmx[3, j, 0] += w * (fnb.imag * p2 + fna.imag * t2)
            if even:
                eltrmx[0, j, 1] += w * (-fna.real * p2 + fnb.real * t2)
                eltrmx[1, j, 1] += w * (-fna.imag * p2 + fnb.imag * t2)
                eltrmx[2, j, 1] += w * (-fnb.real * p2 + fna.real * t2)
                eltrmx[3, j, 1] += w * (-fnb.imag * p2 + fna.imag * t2)
            else:
                eltrmx[0, j, 1] += w * (fna.real * p2 - fnb.real * t2)
                eltrmx[1, j, 1] += w * (fna.imag * p2 - fnb.imag * t2)
                eltrmx[2, j, 1] += w * (fnb.real * p2 - fna.real * t2)
                eltrmx[3, j, 1] += w * (fnb.imag * p2 - fna.imag * t2)
            for p in range(3):
                da = dfna[p]
                db = dfnb[p]
                deltr[p, 0, j, 0] += w * (da.real * p2 + db.real * t2)
                deltr[p, 1, j, 0] += w * (da.imag * p2 + db.imag * t2)
                deltr[p, 2, j, 0] += w * (db.real * p2 + da.real * t2)
                deltr[p, 3, j, 0] += w * (db.imag * p2 + da.imag * t2)
                if even:
                    deltr[p, 0, j, 1] += w * (-da.real * p2 + db.real * t2)
                    deltr[p, 1, j, 1] += w * (-da.imag * p2 + db.imag * t2)
                    deltr[p, 2, j, 1] += w * (-db.real * p2 + da.real * t2)
                    deltr[p, 3, j, 1] += w * (-db.imag * p2 + da.imag * t2)
                else:
                    deltr[p, 0, j, 1] += w * (da.real * p2 - db.real * t2)
                    deltr[p, 1, j, 1] += w * (da.imag * p2 - db.imag * t2)
                    deltr[p, 2, j, 1] += w * (db.real * p2 - da.real * t2)
                    deltr[p, 3, j, 1] += w * (db.imag * p2 - da.imag * t2)
        if s3 < 1e-14:
            break
        n += 1
        for j in range(jx):
            pi[0, j] = pi[1, j]
            pi[1, j] = pi[2, j]
            tau[0, j] = tau[1, j]
            tau[1, j] = tau[2, j]
        fnap = fna
        fnbp = fnb
        for p in range(3):
            dfnap[p] = dfna[p]
            dfnbp[p] = dfnb[p]
        if n > nmx2:
            return -1.0, 0.0, 0.0, eltrmx, dq, deltr

    #Elements of the scattering matrix from the amplitude sums
    for j in range(jx):
        for k in range(2):
            T0 = eltrmx[0, j, k]
            T1 = eltrmx[1, j, k]
            T2 = eltrmx[2, j, k]
            T3 = eltrmx[3, j, k]
            for p in range(3):
                d0 = deltr[p, 0, j, k]
                d1 = deltr[p, 1, j, k]
                d2 = deltr[p, 2, j, k]
                d3 = deltr[p, 3, j, k]
                deltr[p, 0, j, k] = 2.0 * (T2 * d2 + T3 * d3)
                deltr[p, 1, j, k] = 2.0 * (T0 * d0 + T1 * d1)
                deltr[p, 2, j, k] = d0 * T2 + T0 * d2 + d1 * T3 + T1 * d3
                deltr[p, 3, j, k] = d1 * T2 + T1 * d2 - d3 * T0 - T3 * d0
            eltrmx[0, j, k] = T2 ** 2 + T3 ** 2
            eltrmx[1, j, k] = T0 ** 2 + T1 ** 2
            eltrmx[2, j, k] = T0 * T2 + T1 * T3
            eltrmx[3, j, k] = T1 * T2 - T3 * T0
    s = 2.0 * rx * rx
    for p in range(3):
        ds = 4.0 * rx * drx[p]
        dq[0, p] = dqext[p] * s + qext * ds
        dq[1, p] = dqscat[p] * s + qscat * ds
        dq[2, p] = 2.0 * (dctb[p] * s + ctbrqs * ds)
    return qext * s, qscat * s, 2.0 * ctbrqs * s, eltrmx, dq, deltr


@njit(fastmath=True, error_model='numpy', cache=True, nogil=True)
def miescat_d(xlam, iscat, dsize, rs, refindx, theta):
    '''
    Optical properties of a size distribution of spheres (as Scatter_0.miescat) and their derivatives with respect to
    p = (rfr, rfi, dsize[0], dsize[1], dsize[2])

    The radius grid does not depend on the size distribution parameters (ISCAT 1-3), so their derivatives come from
    the derivatives of the distribution; with ISCAT = 4 the radius is rs[0] = dsize[0] (as makephase sets it), so the
    derivative with respect to dsize[0] goes through the size parameter. The adaptive cut-off (rs[1] < rs[0]) changes
    the number of radii in steps, which is not differentiated.

    Inputs
    ______

    As Scatter_0.miescat

    Outputs
    _______

    xscat, xext, thetax, phas :: As Scatter_0.miescat
    dxscat(5), dxext(5), dphas(5,nphas) :: Rate of change of xscat, xext and phas with p
    '''
    NP = 5
    ntheta = len(theta)
    for j in range(ntheta):
        if theta[j] < 0 or theta[j] > 90:
            raise ValueError('miescat_d :: angle < 0 or > 90')
    n90 = 0
    for j in range(ntheta):
        if theta[j] == 90.0:
            n90 += 1
    nphas = 2 * ntheta - 1 if n90 == 1 else 2 * ntheta
    thetax = np.zeros(nphas)
    for i in range(ntheta):
        thetax[i] = theta[i]
    for i in range(ntheta, nphas):
        thetax[i] = 180.0 - thetax[nphas - i - 1]
    pi = np.pi
    phas0 = np.zeros(2 * ntheta)
    dphas0 = np.zeros((NP, 2 * ntheta))
    phas = np.zeros(nphas)
    dphas = np.zeros((NP, nphas))
    func = np.zeros((4, 2 * ntheta))
    dfunc = np.zeros((NP, 4, 2 * ntheta))
    thetd = theta.copy()
    r1 = rs[0]
    delr = rs[2]
    dr1 = np.zeros(NP)
    ddelr = np.zeros(NP)
    if iscat == 4:
        dr1[2] = 1.0
        ddelr[2] = 1.0
    if rs[1] < rs[0]:
        inr = 1000000001
        cont0 = False
    else:
        inr = 1 + int((rs[1] - rs[0]) / rs[2])
        if inr > 1 and inr % 2 != 0:
            inr += 1
        cont0 = True
    nqmax = 0.
    rmax = 0.
    if not cont0:
        if dsize[1] != 0:
            aa = dsize[0]
            bb = dsize[1]
            if iscat == 1:
                rmax = dsize[2] * aa * bb
            elif iscat == 2:
                rmax = np.exp(np.log(aa) - bb ** 2)
            elif iscat == 3:
                rmax = (aa / (bb * dsize[2])) ** (1.0 / dsize[2])
    kscat = 0.0
    kext = 0.0
    anorm = 0.0
    dkscat = np.zeros(NP)
    dkext = np.zeros(NP)
    danorm = np.zeros(NP)
    rfr = refindx[0]
    rfi = refindx[1]
    xscat = 0.0
    xext = 0.0
    dxscat = np.zeros(NP)
    dxext = np.zeros(NP)
    dlog = np.zeros(NP)
    dQs = np.zeros(NP)
    dQe = np.zeros(NP)
    drr = np.zeros(NP)
    dvv = np.zeros(NP)
    for m in range(inr):
        rr = r1 + m * delr
        for p in range(NP):
            drr[p] = dr1[p] + m * ddelr[p]
        xx = 2.0 * pi * rr / xlam
        qext, qscat, cq, eltrmx, dq, deltr = dmie_d(xx, rfr, rfi, thetd)
        #Efficiencies: refractive index directly, radius through the size parameter
        for p in range(NP):
            dx = 2.0 * pi * drr[p] / xlam
            dQe[p] = dq[0, 0] * dx
            dQs[p] = dq[1, 0] * dx
        dQe[0] += dq[0, 1]
        dQe[1] += dq[0, 2]
        dQs[0] += dq[1, 1]
        dQs[1] += dq[1, 2]
        for j in range(ntheta):
            for i in range(4):
                func[i, j] = eltrmx[i, j, 0] if qext >= 0.0 else -999.9
                for p in range(NP):
                    dx = 2.0 * pi * drr[p] / xlam
                    v = deltr[0, i, j, 0] * dx
                    if p == 0:
                        v += deltr[1, i, j, 0]
                    elif p == 1:
                        v += deltr[2, i, j, 0]
                    dfunc[p, i, j] = v if qext >= 0.0 else 0.0
        for j in range(ntheta, nphas):
            for i in range(4):
                func[i, j] = eltrmx[i, nphas - j - 1, 1] if qext >= 0.0 else -999.9
                for p in range(NP):
                    dx = 2.0 * pi * drr[p] / xlam
                    v = deltr[0, i, nphas - j - 1, 1] * dx
                    if p == 0:
                        v += deltr[1, i, nphas - j - 1, 1]
                    elif p == 1:
                        v += deltr[2, i, nphas - j - 1, 1]
                    dfunc[p, i, j] = v if qext >= 0.0 else 0.0

        #Size distribution and the derivatives of its logarithm with respect to dsize
        cont = cont0
        for p in range(NP):
            dlog[p] = 0.0
        if dsize[1] != 0:
            aa = dsize[0]
            bb = dsize[1]
            anr1 = 1.0
            if iscat == 1:
                alpha = dsize[2]
                anr1 = rr ** alpha * np.exp(-rr / (aa * bb))
                dlog[2] = rr / (aa * aa * bb)
                dlog[3] = rr / (aa * bb * bb)
                dlog[4] = np.log(rr)
            elif iscat == 2:
                lr = np.log(rr) - np.log(aa)
                anr1 = 1. / (rr * bb * np.sqrt(2 * pi)) * np.exp(-lr ** 2. / (2. * bb ** 2.))
                dlog[2] = lr / (aa * bb * bb)
                dlog[3] = -1.0 / bb + lr * lr / (bb * bb * bb)
            elif iscat == 3:
                cc = dsize[2]
                anr1 = rr ** aa * np.exp(-bb * rr ** cc)
                dlog[2] = np.log(rr)
                dlog[3] = -rr ** cc
                dlog[4] = -bb * rr ** cc * np.log(rr)
        else:
            anr1 = 1.
        anr = anr1
        nqmax = max(nqmax, anr1 * qscat)
        if not cont:
            if rr < rmax or anr1 * qscat > 1e-06 * nqmax:
                cont = True
        if m % 2 == 0:
            vv = 2.0 * delr / 3.0
        else:
            vv = 4.0 * delr / 3.0
        if m == 0 or m == inr - 1:
            vv = delr / 3.0
        for p in range(NP):
            dvv[p] = vv / delr * ddelr[p]
        if qext >= 0:
            w = anr * vv
            for p in range(NP):
                dw = anr * dlog[p] * vv + anr * dvv[p]
                g = pi * rr * rr
                dg = 2.0 * pi * rr * drr[p]
                for j in range(nphas):
                    dphas0[p, j] += 0.5 * (dw * (func[0, j] + func[1, j]) + w * (dfunc[p, 0, j] + dfunc[p, 1, j]))
                dkscat[p] += dg * qscat * w + g * dQs[p] * w + g * qscat * dw
                dkext[p] += dg * qext * w + g * dQe[p] * w + g * qext * dw
                danorm[p] += dw
            for j in range(nphas):
                phas0[j] += 0.5 * anr * vv * (func[0, j] + func[1, j])
            kscat += pi * rr * rr * qscat * anr * vv
            kext += pi * rr * rr * qext * anr * vv
            anorm += anr * vv
        if anorm > 0.0:
            xscat = float(kscat / anorm * 1e-08)
            xext = float(kext / anorm * 1e-08)
            for p in range(NP):
                dxscat[p] = (dkscat[p] * anorm - kscat * danorm[p]) / (anorm * anorm) * 1e-08
                dxext[p] = (dkext[p] * anorm - kext * danorm[p]) / (anorm * anorm) * 1e-08
            ks = kscat
            dks = dkscat
        else:
            xscat = 0.0
            xext = 0.0
            ks = 1.0
            dks = np.zeros(NP)
        for j in range(nphas):
            phas[j] = xlam * xlam * float(phas0[j] / (np.pi * ks))
            for p in range(NP):
                dphas[p, j] = xlam * xlam * (dphas0[p, j] * ks - phas0[j] * dks[p]) / (np.pi * ks * ks)
        if not cont0 and (not cont):
            return xscat, xext, thetax, phas, dxscat, dxext, dphas
    return xscat, xext, thetax, phas, dxscat, dxext, dphas


##############################################################################################################
##############################################################################################################
#                                  OPTICAL PROPERTIES OF THE AEROSOLS WITH DERIVATIVES
##############################################################################################################
##############################################################################################################

def linear_interpolation_matrix(xnew, xp):
    '''
    Matrix W(len(xnew),len(xp)) such that np.interp(xnew, xp, fp) = W @ fp (np.interp is linear in fp)
    '''
    xnew = np.atleast_1d(np.asarray(xnew, dtype=float))
    E = np.eye(len(xp))
    return np.stack([np.interp(xnew, xp, E[j]) for j in range(len(xp))], axis=-1)


def subfithgm_fd(thetax, phase4pi, dphase4pi, rel=1e-5):
    '''
    Double Henyey-Greenstein parameters fitted by Scatter_0.subfithgm and their derivatives along each column of
    dphase4pi, by central differences of subfithgm (each wavelength's fit is independent, so all wavelengths are
    perturbed in one call); the step is such that the largest relative change of the phase function is rel

    Inputs
    ______

    thetax(nphas) :: Scattering angles (degrees)
    phase4pi(nwave,nphas) :: Phase function normalised to 4 pi
    dphase4pi(nwave,nphas,nq) :: Its derivatives

    Outputs
    _______

    f, g1, g2, rms(nwave) :: As subfithgm
    df, dg1, dg2(nwave,nq) :: Their derivatives
    '''
    from archnemesis.Scatter_0 import subfithgm
    f, g1, g2, rms = subfithgm(thetax, phase4pi)
    nwave = phase4pi.shape[0]
    nq = dphase4pi.shape[2]
    d = np.zeros((3, nwave, nq))
    for q in range(nq):
        dP = dphase4pi[:, :, q]
        s = np.max(np.abs(dP / phase4pi))
        if s == 0.0:
            continue
        h = rel / s
        a = subfithgm(thetax, phase4pi + h * dP)
        b = subfithgm(thetax, phase4pi - h * dP)
        for i in range(3):
            d[i, :, q] = (a[i] - b[i]) / (2 * h)
    return f, g1, g2, rms, d[0], d[1], d[2]


def makephase_d(Scatter, iscat, pars, rs=None, nthreads=1):
    '''
    Optical properties calculated by Scatter.makephase(idust, iscat, pars, rs) for ISCAT 1-4, and their derivatives
    with respect to q = (real refractive index at this wavelength, imaginary refractive index at this wavelength,
    pars[0], pars[1], pars[2]). Each wavelength's optical properties depend only on its own refractive index (the
    refractive index is interpolated from Scatter.WAVER, linearly in the node values; the matrix is returned).

    Inputs
    ______

    Scatter :: Scatter class with WAVE, ISPACE, WAVER, REFIND_REAL, REFIND_IM, THETA, IMIE (and NLPOL for IMIE=2)
    iscat, pars, rs :: As Scatter.makephase
    nthreads :: Number of threads for the Mie calculations (wavelengths in parallel)

    Outputs
    _______

    res :: Dictionary with KEXT, KSCA (NWAVE) and, depending on IMIE, F, G1, G2 (IMIE=0), PHASE (NWAVE,NTHETA) (IMIE=1)
           or WLPOL (NWAVE,NLPOL) (IMIE=2), as makephase sets them, and the derivatives 'd'+name with a trailing axis
           of length 5 (q); Wi (NWAVE,len(WAVER)) the interpolation of the refractive index
    '''
    from archnemesis.Scatter_0 import subfithgm
    if iscat not in (1, 2, 3, 4):
        raise NotImplementedError('makephase_d :: only the Mie scattering cases (ISCAT 1-4) are implemented')
    WAVE = np.asarray(Scatter.WAVE, dtype=float)
    if Scatter.ISPACE == WaveUnitEnum.Wavenumber_cm:
        wavel = 1. / WAVE * 1.0e4
    else:
        wavel = WAVE.copy()
    iord = np.argsort(wavel)
    wavel = wavel[iord]
    nw = len(wavel)
    refindx = np.zeros((nw, 2))
    refindx[:, 0] = np.interp(wavel, Scatter.WAVER, Scatter.REFIND_REAL)
    refindx[:, 1] = np.interp(wavel, Scatter.WAVER, Scatter.REFIND_IM)
    if rs is None:
        rs = np.zeros(3)
        rs[0] = 0.015 * np.min(wavel)
        rs[1] = 0.
        rs[2] = rs[0]
    else:
        rs = np.array(rs, dtype=float)
    if iscat == 4:
        rs = np.zeros(3)
        rs[:] = pars[0]

    #Angles as in makephase (those above 90 folded to 180 - theta)
    THETA = np.asarray(Scatter.THETA, dtype=float)
    theta = np.sort(np.unique(np.where(THETA > 90., 180. - THETA, THETA)))
    pardist = np.zeros(3)
    pardist[0:len(pars)] = pars[:]

    xscat = np.zeros(nw)
    xext = np.zeros(nw)
    dxscat = np.zeros((nw, 5))
    dxext = np.zeros((nw, 5))
    #Each wavelength is independent: in parallel threads if nthreads > 1 (miescat_d releases the GIL)
    def one(iw):
        return miescat_d(wavel[iw], iscat, pardist, rs, refindx[iw], theta)
    if nthreads > 1 and nw > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=nthreads) as executor:
            results = list(executor.map(one, range(nw)))
    else:
        results = [one(iw) for iw in range(nw)]
    thetax = results[0][2]
    phas = np.zeros((nw, len(thetax)))
    dphas = np.zeros((nw, len(thetax), 5))
    for iw, (xs, xe, _, ph, dxs, dxe, dph) in enumerate(results):
        xscat[iw], xext[iw], phas[iw] = xs, xe, ph
        dxscat[iw] = dxs
        dxext[iw] = dxe
        dphas[iw] = dph.T
    phas = phas / (4. * np.pi)
    dphas = dphas / (4. * np.pi)

    #Back to the order of Scatter.WAVE
    def back(a):
        out = np.empty_like(a)
        out[iord] = a
        return out
    xscat, xext, phas = back(xscat), back(xext), back(phas)
    dxscat, dxext, dphas = back(dxscat), back(dxext), back(dphas)
    Wi = np.empty((nw, len(Scatter.WAVER)))
    Wi[iord] = linear_interpolation_matrix(wavel, Scatter.WAVER)

    res = dict(KEXT=xext, KSCA=xscat, dKEXT=dxext, dKSCA=dxscat, Wi=Wi)
    if Scatter.IMIE == 0:
        f, g1, g2, rms, df, dg1, dg2 = subfithgm_fd(thetax, phas * 4. * np.pi, dphas * 4. * np.pi)
        res.update(F=f, G1=g1, G2=g2, dF=df, dG1=dg1, dG2=dg2)
    elif Scatter.IMIE == 1:
        idx = np.array([np.where(thetax == t)[0][0] for t in THETA])
        res.update(PHASE=phas[:, idx], dPHASE=dphas[:, idx, :])
    elif Scatter.IMIE == 2:
        mu = np.cos(thetax / 180. * np.pi)
        W = np.zeros((nw, Scatter.NLPOL))
        dW = np.zeros((nw, Scatter.NLPOL, 5))
        for iw in range(nw):
            W[iw], _ = L.legfit(mu, phas[iw], Scatter.NLPOL - 1, full=True)
            dW[iw] = L.legfit(mu, dphas[iw], Scatter.NLPOL - 1)
        res.update(WLPOL=W, dWLPOL=dW)
    return res


OPTICAL_PROPERTIES = ('KEXT', 'KSCA', 'F', 'G1', 'G2', 'PHASE', 'WLPOL')


def chain_optical_derivatives(res, dn_dx, dk_dx, dpars_dx):
    '''
    Derivatives of the optical properties from makephase_d with respect to a state vector x, given the derivatives
    of the real and imaginary refractive index at each wavelength, dn_dx and dk_dx (NWAVE,NX), and of the size
    parameters, dpars_dx (3,NX). Returns a new dictionary.
    '''
    out = dict(res)
    for name in OPTICAL_PROPERTIES:
        key = 'd' + name
        if key in res:
            d = res[key]
            shape = (d.shape[0],) + (1,) * (d.ndim - 2) + (dn_dx.shape[1],)
            out[key] = (d[..., 0:1] * dn_dx.reshape(shape) + d[..., 1:2] * dk_dx.reshape(shape)
                        + d[..., 2:5] @ dpars_dx)
    return out


def kk_matrix(vi, vm):
    '''
    Matrix M(N,N) such that Scatter_0.kk_new_sub(vi, k, vm, nm) = nm + M @ k (kk_new_sub is linear in the imaginary
    refractive index: the same sums with the trapezoid weights, the exclusions and the interpolation of k at vm)
    '''
    vi = np.asarray(vi, dtype=float)
    N = len(vi)
    rev = vi[0] > vi[-1]
    va = vi[::-1] if rev else vi
    dv = np.diff(va)
    c = np.zeros(N)
    c[:-1] += 0.5 * dv
    c[1:] += 0.5 * dv
    wm = np.array([np.interp(vm, va, np.eye(N)[j]) for j in range(N)])
    alpha = va[None, :] ** 2 - va[:, None] ** 2
    beta = va ** 2 - vm ** 2
    mask = (alpha != 0) & (beta != 0)[None, :]
    with np.errstate(divide='ignore', invalid='ignore'):
        ia = np.where(mask, 1.0 / alpha, 0.0)
        ib = np.where(mask, 1.0 / beta[None, :], 0.0)
    M = (c * va)[None, :] * ia
    M -= np.diag(va * (ia * c[None, :]).sum(1))
    M -= (c * va)[None, :] * ib
    M += np.outer((ib * c[None, :]).sum(1) * vm, wm)
    M *= -2.0 / np.pi
    if rev:
        M = M[::-1, ::-1]
    return M


def model444_d(Scatter, iscat, xprof, haze_params, darkening=1.0, nthreads=1):
    '''
    Optical properties set by model 444 (Model444.calculate) and their derivatives with respect to its state vector
    xprof = [ln(a), ln(b), ln(k_im at the nodes of the 444 file)]:

        size parameters from ln(a), ln(b) (ISCAT 1: alpha = (1 - 3b)/b);
        ln(k_im) at the nodes (times the darkening factor) interpolated with VERINT onto Scatter.WAVE;
        real refractive index by Kramers-Kronig on that grid (constant NREAL for a single node);
        makephase on that grid;
        KEXT and KSCA normalised at WAVE_NORM.

    Outputs
    _______

    res :: Dictionary with KEXT, KSCA, and F, G1, G2 / PHASE / WLPOL as makephase_d, and the derivatives 'd'+name with
           a trailing axis of length len(xprof); NORM is the extinction cross section used for the normalisation
    Scatter.WAVER, Scatter.REFIND_REAL, Scatter.REFIND_IM are set to the refractive index of model 444, as
    Model444.calculate does
    '''
    from archnemesis.Models.PreRTModels.model_444 import _verint, refind_nemesis
    xprof = np.asarray(xprof, dtype=float)
    nx = len(xprof)
    a = float(np.exp(xprof[0]))
    b = float(np.exp(xprof[1]))
    dpars = np.zeros((3, nx))
    if iscat == 1:
        pars = (a, b, (1 - 3 * b) / b)
        dpars[0, 0] = a
        dpars[1, 1] = b
        dpars[2, 1] = -1.0 / b
    elif iscat == 2:
        pars = (a, b, 0.0)
        dpars[0, 0] = a
        dpars[1, 1] = b
    elif iscat == 4:
        pars = (a, 0.0, 0.0)
        dpars[0, 0] = a
    else:
        raise NotImplementedError('model444_d :: ISCAT 1, 2 and 4 only')

    WAVE = np.asarray(Scatter.WAVE, dtype=float)
    nw = len(WAVE)
    haze_waves = np.asarray(haze_params['WAVE'], dtype=float)
    log_nimag = np.log(float(darkening)) + xprof[2:]
    nnode = len(log_nimag)

    #Imaginary refractive index on Scatter.WAVE and its derivatives
    if nnode == 1:
        kw = np.exp(log_nimag[0]) * np.ones(nw)
        dkw = np.zeros((nw, nx))
        dkw[:, 2] = kw
    else:
        V = np.stack([_verint(haze_waves, np.eye(nnode)[j], WAVE) for j in range(nnode)], axis=1)
        kw = np.exp(_verint(haze_waves, log_nimag, WAVE))
        dkw = np.zeros((nw, nx))
        dkw[:, 2:] = kw[:, None] * V

    #Real refractive index (Kramers-Kronig) and its derivatives
    WAVER, REFIND_REAL, REFIND_IM = refind_nemesis(Scatter, haze_waves, log_nimag, float(haze_params['WAVE_REF']),
                                                   float(haze_params['NREAL']))
    if Scatter.ISPACE == WaveUnitEnum.Wavenumber_cm:
        wavel, ref_l = 1.0e4 / WAVE, 1.0e4 / float(haze_params['WAVE_REF'])
    else:
        wavel, ref_l = WAVE, float(haze_params['WAVE_REF'])
    iord = np.argsort(wavel)
    if nnode == 1:
        dnw = np.zeros((nw, nx))
    else:
        dn_sorted = kk_matrix(WAVER, ref_l) @ dkw[iord]
        dnw = np.empty_like(dn_sorted)
        dnw[iord] = dn_sorted

    Scatter.WAVER, Scatter.REFIND_REAL, Scatter.REFIND_IM = WAVER, REFIND_REAL, REFIND_IM
    res = makephase_d(Scatter, iscat, pars, nthreads=nthreads)
    res = chain_optical_derivatives(res, dnw, dkw, dpars)

    #Normalisation of the extinction and scattering at WAVE_NORM
    wnorm = float(haze_params['WAVE_NORM'])
    Wn = linear_interpolation_matrix(wnorm, WAVE)[0]
    xn = np.interp(wnorm, WAVE, res['KEXT'])
    dxn = Wn @ res['dKEXT']
    for name in ('KEXT', 'KSCA'):
        v, d = res[name], res['d' + name]
        res['d' + name] = (d * xn - v[:, None] * dxn[None, :]) / xn ** 2
        res[name] = v / xn
    res['NORM'] = xn
    return res
