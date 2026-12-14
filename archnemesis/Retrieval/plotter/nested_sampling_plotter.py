
import dataclasses as dc
from typing import ClassVar#, TYPE_CHECKING

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


import archnemesis as ans

from .base_plotter import BasePlotter

#if TYPE_CHECKING:
#	from ..Retrieval import Retrieval

import archnemesis.cfg.logs as logging
_lgr = logging.getLogger(__name__)
_lgr.setLevel(logging.DEBUG)



@dc.dataclass(slots=True)
class NestedSamplingPlotter(BasePlotter):
	plot_name : ClassVar[str] = 'nested_sampling'
	
	def can_plot(self):
		return self.retrieval.RetrievalEngine is not None and isinstance(self.retrieval.RetrievalEngine, ans.NestedSampling_0)
	
	def _before_plot(self):
		return
	
	def _plot_impl(self):
		return self.__class__.plot_fn(self.retrieval.RetrievalEngine)

	@classmethod
	def plot_fn(cls, NestedSampling : ans.NestedSampling_0, f=None) -> tuple[mpl.figure.Figure, tuple[np.ndarray[mpl.axes.Axes]]]:
		"""
		Cornerplot of results with analytical prior.
		"""
		
		import pymultinest
		import corner
		
		n_params_varied = len(NestedSampling.sv_variable_param_names)
		
		
		# Initialize the analyzer
		analyser = pymultinest.Analyzer(n_params=NestedSampling.n_params, outputfiles_basename=NestedSampling.prefix)
		#s = a.get_stats()
		
		
		
		# fig info
		fig_spec = dict(
			figsize=(12,12)
		)
		
		# subfig info
		subfig_spec = dict(
			nrows=1, 
			ncols=1, 
			squeeze=False
		)
		
		# subplot info
		subplot_spec = dict(
			nrows=n_params_varied, 
			ncols=n_params_varied,
			squeeze=False,
			sharey='row',
			sharex='col'
		)
		
		f = plt.figure(**fig_spec) if f is None else f
		subfigs = f.subfigures(**subfig_spec).flatten()
		sf_axes = tuple(subfig.subplots(**subplot_spec) for subfig in subfigs)
		
		subfig = subfigs[0]
		axes = sf_axes[0]

		prior_means = NestedSampling.XA
		prior_stds = NestedSampling.XA_ERR

		

		_lgr.info('Creating marginal plot ...')

		# Extract data and weights
		data_array = analyser.get_data()
		_lgr.info(f'{data_array.shape=}')
		weights = data_array[:, 0]
		data = data_array[:, 2:]

		# Apply weight mask (optional, depending on your data)
		mask = np.ones(weights.shape, dtype=bool)
		#mask = weights > 1e-04
		data_masked = data[mask, :]
		weights_masked = weights[mask]

		for i in range(NestedSampling.n_params):
			for j in range(NestedSampling.n_params):
				if i < j:
					axes[i,j].set_axis_off()

		# Determine axis ranges from posterior samples
		ranges = []
		for i in range(NestedSampling.n_params):
			min_val = np.nanmin(data_masked[:, i])
			max_val = np.nanmax(data_masked[:, i])
			diff = max_val - min_val
			ranges.append((min_val-0.05*diff, max_val+0.05*diff))

		# Plot posterior samples
		corner.corner(
			data_masked,
			fig = subfig,
			weights=weights_masked,
			labels=NestedSampling.sv_variable_param_names,
			show_titles=True,
			color='blue',
			range=ranges,
			bins=100,  # Adjust as needed
			hist_kwargs={'density': True},
			plot_contours=True,
			fill_contours=False,
			contour_colors=['blue'],
			smooth=1.0,
			data_kwargs={'alpha': 0.5},  # Adjust transparency
		)

		for i in range(len(NestedSampling.sv_variable_param_names)):
			ax = axes[i, i]
			x = np.linspace(ranges[i][0], ranges[i][1], 1000)
			y = (
				(1 / (np.sqrt(2 * np.pi) * prior_stds[NestedSampling.sv_variable_param_idxs[i]]))
				* np.exp(-0.5 * ((x - prior_means[NestedSampling.sv_variable_param_idxs[i]]) / prior_stds[NestedSampling.sv_variable_param_idxs[i]])**2)
			)
			y *= np.max(np.histogram(data_masked[:, i], bins=50, density=True)[0])
			ax.plot(x, y, color='red', lw=2, label='Prior')

		# Add legends
		
		legend_elements = [
			Line2D([0], [0], color='blue', lw=2, label='Posterior'),
			Line2D([0], [0], color='red', lw=2, label='Prior')
		]
		subfig.legend(handles=legend_elements, loc='upper right')
		
		
		
		return f, axes
	