import pytest
import os
import copy
import numpy as np

import archnemesis as ans


def read_test_case(test_dir, runname='cirstest'):
    '''
    Input files of runname in test_dir (relative to the archNEMESIS path), read from that directory; the working
    directory is restored afterwards
    '''
    cwd = os.getcwd()
    os.chdir(os.path.join(ans.archnemesis_path(), test_dir))
    try:
        return ans.Files.read_input_files(runname)
    finally:
        os.chdir(cwd)


def jacobian_check(test_dir, entries, steps, tolerance, imie=None):
    '''
    Analytical Jacobian (jacobian_nemesis) against central differences of the forward model (nemesisfm) for the given
    state vector entries, optionally with another phase function representation (Scatter.IMIE)
    '''
    Atmosphere, Measurement, Spectroscopy, Scatter, Stellar, Surface, CIA, Layer, Variables, Retrieval = \
        read_test_case(test_dir)
    if imie is not None:
        Scatter.IMIE = imie
    #Some entries are fixed (FIX=1, from their very small a priori errors) and would have zero gradients
    Variables.FIX[:] = 0

    def forward_model(xn):
        fm = ans.ForwardModel_0(Atmosphere=copy.deepcopy(Atmosphere), Measurement=copy.deepcopy(Measurement),
                                Spectroscopy=Spectroscopy, Scatter=copy.deepcopy(Scatter), Stellar=Stellar,
                                Surface=copy.deepcopy(Surface), CIA=CIA, Layer=copy.deepcopy(Layer),
                                Variables=copy.deepcopy(Variables), Telluric=None)
        fm.Variables.XN = np.array(xn, dtype=float)
        return fm

    y0, K = forward_model(Variables.XA).jacobian_nemesis(NCores=1, analytical_gradient=True)
    for ix, h in zip(entries, steps):
        xp = Variables.XA.copy()
        xp[ix] += h
        xm = Variables.XA.copy()
        xm[ix] -= h
        fd = (forward_model(xp).nemesisfm()[:, 0] - forward_model(xm).nemesisfm()[:, 0])/(2*h)
        assert np.max(np.abs(K[:, ix] - fd)) < tolerance * np.max(np.abs(fd)), ix


def test_jacobian_thermal_emission():
    '''
    Thermal emission (k-tables, collision-induced absorption, hydrostatic heights): temperature at four levels of the
    profile (model 0)
    '''
    jacobian_check('tests/files/Jupiter_CIRS_nadir_thermal_emission/', (0, 10, 30, 50), (1e-2,)*4, 1e-5)


@pytest.mark.parametrize('imie', [0, 1])
def test_jacobian_multiple_scattering(imie):
    '''
    Multiple scattering (adjoint), with a cloud of model 47 and the optical properties of model 444 (Mie theory) as
    double Henyey-Greenstein (IMIE=0) or tabulated (IMIE=1) phase functions. State vector entries: temperature at
    level 30 (30), cloud ln(tau), ln(p), ln(width) (81-83), haze ln(a) (84) and ln(k_im) at one node (87)
    '''
    #Temperature in K: with the hydrostatic adjustment the forward model has steps of ~1e-15 of the spectrum
    #(independent of the perturbation), so its central differences need a step of a fraction of a K. The other
    #entries are logarithms
    jacobian_check('tests/files/Jupiter_CIRS_angled_thermal_emission_scattering/', (30, 81, 82, 83, 84, 87),
                   (2e-1, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4), 1e-4, imie=imie)
