
from pathlib import Path

from .itr_file_set import ItrFileSet

if __name__ == '__main__':
	import sys
	
	targets = sys.argv[1:]
	
	assert all([target.endswith('.itr') for target in targets]), "archnemesis.analysis.compare only works for *.itr files at the moment."
	
	assert all([Path(target).exists() for target in targets]), "One or more of the specified *.itr files does not exist."
	
	itr = 0
	do_next_itr = True
	while do_next_itr:
		do_next_itr = ItrFileSet([Path(target) for target in targets]).plot(itr=itr)
		itr += 1