.. raw:: html

   <p align="center">
     <img src="https://raw.githubusercontent.com/juanaldayparejo/archnemesis-dist/main/docs/images/archnemesis_logo_white_background.png" alt="archNEMESIS logo" width="400"/>
   </p>

=========================

.. image:: https://img.shields.io/badge/version-v1.2.0-red
  :target: https://doi.org/10.5281/zenodo.24686953

.. image:: https://img.shields.io/badge/readthedocs-latest-blue
   :target: https://archnemesis.readthedocs.io

.. image:: https://img.shields.io/badge/github-code-green
   :target: https://github.com/juanaldayparejo/archnemesis-dist

.. image:: https://img.shields.io/badge/archNEMESIS-reference-yellow
   :target: https://doi.org/10.5334/jors.554

.. image:: https://img.shields.io/badge/NEMESIS-reference-yellow
   :target: https://doi.org/10.1016/j.jqsrt.2007.11.006

.. image:: https://img.shields.io/badge/discord-join-pink
   :target: https://discord.gg/Te43qbrVFK
__________

ArchNEMESIS is an open source Python package developed for the analysis of remote sensing spectroscopic observations of planetary atmospheres. 
It is based on the widely used NEMESIS (Non-linear Optimal Estimator for MultivariatE Spectral analySIS) radiative transfer and retrieval tool, 
which has been extensively used for the investigation of a wide variety of planetary environments.

ArchNEMESIS is currently maintained by `Juan Alday <https://research.open.ac.uk/people/ja22256>`_ and `Joseph Penn <https://www.physics.ox.ac.uk/our-people/penn>`_.
The `NEMESIS <https://nemesiscode.github.io/index.html>`_ algorithm, code archNEMESIS is based on, was originally developed by `Patrick Irwin <https://www.physics.ox.ac.uk/our-people/irwin>`_.

In this website, we aim to provide a detailed description of the code and its functionalities. In addition, we include several jupyter notebooks
to help users get used to some of these functionalities. 

If interested users are missing key points in the documentation, would appreciate seeing jupyter notebooks for certain purposes, or want to report issues, please do so by contacting us or joining our `Discord <https://discord.gg/Te43qbrVFK>`_ channel.

Installation
------------

archNEMESIS is tested with **Python 3.10–3.13**.

We recommend using a clean Python environment. Choose either Python's built-in ``venv`` or Conda (including Anaconda or Miniconda); either is fine for both installation methods below.

Creating an environment
^^^^^^^^^^^^^^^^^^^^^^^

Using ``venv``
~~~~~~~~~~~~~~

Create an environment with a supported Python version:

.. code-block:: bash

   python -m venv archnemesis-env

Activate it in ``bash`` or ``zsh``:

.. code-block:: bash

   source archnemesis-env/bin/activate

For ``csh`` or ``tcsh``, use this instead:

.. code-block:: csh

   source archnemesis-env/bin/activate.csh

Using Conda
~~~~~~~~~~~

Alternatively, create and activate a Conda environment (Python 3.12 is used here):

.. code-block:: bash

   conda create -n archnemesis python=3.12
   conda activate archnemesis

Conda manages the environment, but archNEMESIS itself is installed using ``pip``.

With your chosen environment active, select one of the following installation methods.

Installing from PyPI
^^^^^^^^^^^^^^^^^^^^

For the latest stable release, run:

.. code-block:: bash

   pip install archnemesis

This installs archNEMESIS along with its dependencies. It is the recommended method if you want to use the library without editing the source code.

Installing from GitHub (developer mode)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For the latest development version, clone the repository, move into its directory, and install in editable mode:

.. code-block:: bash

   git clone https://github.com/juanaldayparejo/archnemesis-dist.git
   cd archnemesis-dist
   pip install --editable .

This installs archNEMESIS along with its required dependencies while keeping the source editable. Changes to the local source code are reflected without reinstalling the package.

Downloading archNEMESIS spectroscopic databases
-------------------------------------------------

Several features of archNEMESIS, including the calculation of absorption cross sections and correlated-*k* coefficients, rely on spectroscopic line parameters from databases such as HITRAN, HITEMP, GEISA, and ExoMol. To perform these calculations, the spectroscopic line data must be stored in the archNEMESIS database format.

Reference spectroscopic databases compatible with archNEMESIS are available from our DIGITAL.CSIC collection.

.. image:: _static/digital_csic_logo.png
   :alt: DIGITAL.CSIC
   :width: 250px
   :align: center
   :target: https://digital.csic.es/handle/10261/435473

Users wishing to work with spectroscopic databases that are not included in this collection can generate their own archNEMESIS-formatted databases. If you require assistance with this process, please contact us.


Citing archNEMESIS
--------------------

If archNEMESIS has been significant in your research, we suggest citing the following articles:

- archNEMESIS reference publication:
   - Alday, J., Penn, J., Irwin, P., Mason, J., Yang, J. and Dobinson, J. (2025) archNEMESIS: An Open-Source Python Package for Analysis of Planetary Atmospheric Spectra, *Journal of Open Research Software*, 13(1), p. 10. doi: `10.5334/jors.554 <https://doi.org/10.5334/jors.554>`_


- NEMESIS reference publication:
   - Irwin, P. G. J., Teanby, N. A., De Kok, R., Fletcher, L. N., Howett, C. J. A., Tsang, C. C. C., ... & Parrish, P. D. (2008). The NEMESIS planetary atmosphere radiative transfer and retrieval tool. *Journal of Quantitative Spectroscopy and Radiative Transfer*, 109(6), 1136-1150. doi: `10.1016/j.jqsrt.2007.11.006 <https://doi.org/10.1016/j.jqsrt.2007.11.006>`_



Revision history
-----------------------------

- `1.2.0 <https://doi.org/10.5281/zenodo.24686953>`_ (30 November, 2026)
   - New adding-doubling multiple scattering core, about 6x faster.
   - Analytical Jacobians for multiple scattering calculations.
   - Analytical derivatives now include the change of the layers with temperature (hydrostatic heights, layer pressures and amounts).
   - Analytical derivatives of the aerosol optical properties of model 444.
   - Analytical derivatives implemented for models 1, 9, 20, 32, 54 and 66.
   - Look-up tables are now read once per run, and faster overlapping of the k-distributions of different gases.
   - Added tests and an example notebook on analytical Jacobians.

- `1.1.1 <https://doi.org/10.5281/zenodo.24686879>`_ (30 November, 2026)
   - Added models 4, 7, 11, 20, 54, 76, 103, 501.
   - Include functionality to calculate k-tables with archNEMESIS.
   - Created spectroscopic database for GEISA2020.
   - Added first draft of Contributors Guide by Jack Dobinson.
   - Fixed support for reading look-up tables on Mac.
   - Incorporated new gases into dictionary.
   - Added first version of Retrieval master class.
   - Fixed thread allocation in parallel computations.
   - Fixed CIA errors when calculation exceeded the look-up table range.
   - Optimised definition of calculation wavelengths based on the required calculations.
   - Added flags to turn on/off opacity contributions in the forward model.
   - Closer agreement with NEMESIS-Fortran from interpolation changes.
   - Fixed derivatives of some models.

- `1.1.0 <https://doi.org/10.5281/zenodo.20841873>`_ (25 June, 2026)
   - Option for custom planet parameters.
   - Calculations for selection averaging points for disc-averaged measurements.
   - Implementation of special forward model for primary transit observations of exoplanets.
   - Filter signal integration for modelling radiometer-like instruments.
   - Implementation of first version of Emissions_0 class for modelling atmospheric emissions.
   - Optimised code to allow for fewer classes to be defined.
   - Major update in line data calculations: created archNEMESIS format for storing spectroscopic line data.
   - Major update in line data calculations: optimised absorption cross section calculations with numba.
   - Major update in line data calculations: implemented functionality to calculation a pseudo-continuum from weak lines.
   - Major update in line data calculations: implemented functionality to run calculation of cross sections at runtime (ILBL=1).

- `1.0.6 <https://doi.org/10.5281/zenodo.17948742>`_ (16 December, 2025)
   - Fixing bugs to reconcile results with NEMESIS.
   - Implemented LineData class with functionality to extract data from HITRAN using HAPI.
   - Implemented first version of cross section calculations.
   - Combined radiative transfer calculations with and without gradients in same function (CIRSradg is now CIRSrad(gradients=True)).
   - Added forward modelling error capabilities.
   - First implementation of nemesisdisc, forward model type for gradient calculations (no scattering) and multiple averaging points.
   - Added functionality to read information from previous retrievals (LIN parameter).
   - Implemented AOTF spectrometer modelling capabilities in nemesisSO.
   - Implemented integration of signal across filters in nemesis (for modelling spectra from radiometers).

- `1.0.5 <https://doi.org/10.5281/zenodo.15839794>`_ (8 July, 2025)
    - New release of archNEMESIS for publication at Journal of Open Research Software.
    - Fixed minor bugs throughout the code.
    - Added unit test for calculation of optical properties using Mie Theory.
    - Updated setup file to avoid dependency conflicts.

- `1.0.4 <https://doi.org/10.5281/zenodo.15789739>`_ (2 July, 2025)
    - New release of archNEMESIS for release on PyPI and Docker Hub.

- `1.0.3 <https://doi.org/10.5281/zenodo.15699119>`_ (19 June, 2025)
    - New release of archNEMESIS for first release on PyPI.

- `1.0.2 <https://doi.org/10.5281/zenodo.15698743>`_ (19 June, 2025)
    - Fixed minor bugs throughout the code.
    - Included new model parameterisations.
    - Included new automatic tests (e.g., forward models for solar occultation and limb geometry).
    - Flags now identified with ENUMS rather than magic numbers.
    - Model parameterisations now defined as classes.

- `1.0.1 <https://doi.org/10.5281/zenodo.15123560>`_ (2 April, 2025)
    - Fixed minor bugs throughout the code.
    - Implementation of Oren-Nayar surface reflectance model.
    - Implementation of different surface reflectance models in multiple scattering calculations.
    - Included new automatic tests.
    - Included new model parameterisations.

- `1.0.0 <https://doi.org/10.5281/zenodo.14746548>`_ (27 January, 2025)
    - First release for publication at Journal of Open Research Software.

Dependencies
-----------------------------

- Numerical calculations: `numpy <https://numpy.org/>`_; `scipy <https://scipy.org/>`_
- Visualisations: `matplotlib <https://matplotlib.org/>`_; `basemap <https://matplotlib.org/basemap/stable/>`_; `corner <https://corner.readthedocs.io/en/latest/>`_
- File handling: `h5py <https://www.h5py.org/>`_
- Optimisation: `numba <https://numba.pydata.org/>`_; `joblib <https://joblib.readthedocs.io/en/stable/>`_
- Nested sampling: `pymultinest <https://johannesbuchner.github.io/PyMultiNest/>`_ 
- Extraction of ERA-5 model profiles: `cdsapi <https://pypi.org/project/cdsapi/>`_; `pygrib <https://jswhit.github.io/pygrib/>`_  

.. toctree::
   :maxdepth: 2

.. toctree::
   :caption: General Structure
   :hidden:
   
   documentation/general_structure.ipynb
 
.. toctree::
   :caption: Reference classes
   :hidden:
   
   documentation/reference_classes.ipynb

.. toctree::
   :caption: Gas species information
   :hidden:
   
   documentation/gas_information.md

.. toctree::
   :caption: Model parameterisations
   :hidden:
   
   documentation/model_parameterisations.ipynb

.. toctree::
   :caption: Forward Model
   :hidden:
   
   documentation/forward_model.ipynb
 
.. toctree::
   :caption: Retrievals
   :hidden:
   
   documentation/retrievals.ipynb
   
.. toctree::
   :caption: Examples
   :hidden:
   
   examples

.. toctree::
   :caption: Contributors Guide
   :hidden:

   documentation/contributors_guide.md
