
from pathlib import Path
import dataclasses as dc
import contextlib

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

from archnemesis.OptimalEstimation_0 import IterationData

@dc.dataclass(slots=True)
class ItrFileSet:
	itr_paths : tuple[Path]
	
	_iteration_sets : None | tuple[tuple[IterationData]] = dc.field(default=None, compare=False, repr=False, hash=False)
	_iteration_set_lengths : None | tuple[int] = dc.field(default=None, compare=False, repr=False, hash=False)
	
	@property
	def iteration_sets(self):
		if self._iteration_sets is None:
		
			def get_iters(itr_path : Path) -> tuple[IterationData]:
				with contextlib.chdir(itr_path.parent):
					return tuple(IterationData.read_itr(f'{itr_path.stem}'))
			
			self._iteration_sets = tuple(get_iters(p) for p in self.itr_paths)
		return self._iteration_sets
	
	@property
	def iteration_set_lengths(self):
		if self._iteration_set_lengths is None:
			self._iteration_set_lengths = tuple(len(x) for x in self.iteration_sets)
		return self._iteration_set_lengths
	
	@property
	def n_iteration_sets(self):
		return len(self.itr_paths)
	
	def plot(self, itr : int = -1, fig : None | mpl.figure.Figure = None) -> bool:
		# Return True if we had some data to plot for the `itr`
		print(f'{self.iteration_set_lengths=}')
		if all(itr >= x for x in self.iteration_set_lengths):
			return False
		
		
		colors = mpl.color_sequences['tab10']
		
		if fig is None:
			fig = plt.figure(figsize=(12,8))
		
		figs = fig.subfigures(2,1, height_ratios=(1,4))
		
		axes = figs[0].subplots(2, 1).flatten()
		axes_iter = iter(axes)
		
		
		ax = next(axes_iter)
		ax.set_xlabel('iteration')
		ax.set_ylabel('chisq')
		for i, iter_set in enumerate(self.iteration_sets):
			iter_num = np.array([x.ITER for x in iter_set])
			chisq_history = np.array([x.CHISQ for x in iter_set])
			ax.plot(iter_num, chisq_history, label=f'{self.itr_paths[i].parent.stem}', c=colors[i], alpha=0.6)
			ax.axvline(itr, color='black', ls='--', alpha=0.3)
		ax.legend()
		ax.set_yscale('log')
		
		
		
		ax = next(axes_iter)
		ax.set_xlabel('iteration')
		ax.set_ylabel('phi')
		for i, iter_set in enumerate(self.iteration_sets):
			iter_num = np.array([x.ITER for x in iter_set])
			phi_history = np.array([x.PHI for x in iter_set])
			ax.plot(iter_num, phi_history, label=f'{self.itr_paths[i].parent.stem}', c=colors[i], alpha=0.6)
			ax.axvline(itr, color='black', ls='--', alpha=0.3)
		#ax.legend()
		ax.set_yscale('log')
		
		
		figs_2 = figs[1].subfigures(2,1, height_ratios=(1,2) )
		axes = figs_2[0].subplots(2, 1).flatten()
		axes_iter = iter(axes)
		
		
		ax = next(axes_iter)
		ax.set_title(f'state vector at iteration {itr}')
		ax.set_xlabel('state vector element number')
		ax.set_ylabel('state vector value')
		for i, iter_set in enumerate(self.iteration_sets):
			if self.iteration_set_lengths[i] <= itr:
				continue
			itr_state_vector = np.array(iter_set[itr].XN)
			#print(f'{i=} {itr_state_vector=}')
			ax.plot(itr_state_vector, label=f'{self.itr_paths[i].parent.stem}', c=colors[i], alpha=0.6)
		ax.plot(np.array(iter_set[0].XA), label='apriori', linestyle=':', c='black', alpha=0.3)
		#ax.legend()
		
		
		ax = next(axes_iter)
		ax.set_title(f'modelled spectra at iteration {itr}')
		ax.set_xlabel('spectra element number')
		ax.set_ylabel('spectra value')
		for i, iter_set in enumerate(self.iteration_sets):
			if self.iteration_set_lengths[i] <= itr:
				continue
			itr_spectra = np.array(iter_set[itr].YN)
			ax.plot(itr_spectra, label=f'{self.itr_paths[i].parent.stem}', c=colors[i], alpha=0.6)
		#ax.legend()
		
		
		
		axes = figs_2[1].subplots(self.n_iteration_sets, 2, sharex=True, sharey=True).T.flatten()
		axes_iter = iter(axes)
		
		figs_2[1].suptitle(f'Jacobians at iteration {itr}')
		
		
		
		for i, iter_set in enumerate(self.iteration_sets):
			ax = next(axes_iter)
			if self.iteration_set_lengths[i] <= itr:
				continue
			data = np.array(iter_set[itr].KK)
			vmax = np.max(np.abs(data))
			vmin = -1*vmax
			if vmax == vmin:
				vmax = vmax + 1
				vmin = vmin - 1
			ax.set_title(f'{self.itr_paths[i].parent.stem} [{vmin:07.2E}, {vmax:07.2E}]')
			if i == (self.n_iteration_sets-1):
				ax.set_xlabel('meas index')
			ax.set_ylabel('sv index')
			ax.pcolormesh(data, cmap='bwr', vmin=vmin, vmax=vmax)
		#ax.legend()
		
		longest_itr_set_idx = np.argmax(self.iteration_set_lengths)
		
		for i, iter_set in enumerate(self.iteration_sets):
			ax = next(axes_iter)
			if self.iteration_set_lengths[i] <= itr:
				continue
			
			if longest_itr_set_idx == i:
				ax.remove()
				continue
			data = np.array(iter_set[itr].KK - self.iteration_sets[longest_itr_set_idx][itr].KK)
			vmax = np.max(np.abs(data))
			vmin = -1*vmax
			if vmax == vmin:
				vmax = vmax + 1
				vmin = vmin - 1
			
			ax.set_title(f'{self.itr_paths[i].parent.stem} - {self.itr_paths[longest_itr_set_idx].parent.stem}\n[{vmin:07.2E}, {vmax:07.2E}]')
			
			if i == (self.n_iteration_sets-1):
				ax.set_xlabel('meas index')
			ax.set_ylabel('sv index')
			ax.pcolormesh(data, cmap='bwr', vmin=vmin, vmax=vmax)
		
		
		plt.show()
		
		return True
		
		