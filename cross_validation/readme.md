# Cross Validation #


## Intent ##

We want to ensure that all input methods and retrieval engines of archNEMESIS give broadly the same results, and that they agree with FORTRAN-NEMESIS. Therefore, we need a quick way to run any specific retrieval with all input methods, retrieval engines, and also using FORTRAN-NEMESIS.

## Example ##

Enter the cross validation directory via

```
cd ~/repos/archnemesis_dist/cross_validation
```

Select a retrieval to copy the input files of, we will use one of the examples. Use `setup.sh` to create a
new directory to hold the cross-validation runs and copy the required input files to the 'original_inputs' subdirectory.

NOTE: the "~/repos/archnemesis_dist/cross_validation/LOCAL" directory has been excluded from `git` so we will not
pollute the repository with cross-validation runs that are saved in this directory.

```
./setup.sh ~/repos/archnemesis-dist/docs/examples/Neptune_JWST_nested_sampling/neptune.inp ./LOCAL/jwst_example
```

Once the input files are saved, we can create the retrievals we will compare against eachother using `reset.sh`

```
./reset.sh ./LOCAL/jwst_example
```

After the 'retrievals' subdirectories have been created and populated with the correct type of input files, we
run each of the retrievals in turn. In our case, to make the nested sampling run quickly we reduce the
number of live points to just 10 (instead of the default 400).

```
./run.sh ./LOCAL/jwst_example --nested_sampling:: --n_live_points 10
```

All of the retrievals in './LOCAL/jwst_example/retrievals/**' should give the same results. Use the scripts in
'~/repos/archnemesis-dis/cross_validation/analysis' to compare them.



## Scripts ##

setup.sh

	USAGE: ${script_name} [-h] <path> <path>
	
	Creates the cross-valication folder structure.
	
	Positional Arguments:
		target_input <path>
			The main input file (*.h5 or *.inp) to base a cross-validation upon
	
		cross_validation_dir <path>
			The directory within which to store the cross validation
	
	Keyword Arguments:
		-h --help
			Print this help message


reset.sh

	USAGE: ${script_name} [-h] <path> [<str>...]
		
	Copies original input files (stored by setup.sh) into the cross-validation
	retrieval directories. Will delete and re-create directories if they are 
	already present.
	
	Positional Arguments:
		cross_validation_dir <path>
			The directory within which to store the cross validation
	
		extra_archnemesis_args [<str>...]
			Extra arguments are passed directly to archnemesis when converting from one
			input format to another.
	
	Keyword Arguments:
		-h --help
			Print this help message


run.sh

	USAGE ${script_name} <path> [--::] [-h] [-s <str> [<str>...]] [--archnemesis::] [--optimal_estimation::] [--nested_sampling::] [--fortran_nemesis::] [<str>...]
		
	Loops through cross-validation retrieval directories and runs the retrievals 
	using archnemesis and fortran_nemesis as required.
	
	Positional Arguments:
		<path>
			The path to the directory that contains the cross validation to run.
	
	Keyword Arguments:
		-h --help
			Print this help message
		
		-s --skip <str> [<str>...]
			Skip retrievals where any of the input, retrieval, or executable types match the strings
			given. The known values are:
				 cv_input_types[2]:
					hdf5
					legacy
				cv_executable_types[2]:
					archnemesis
					fortran_nemesis
				cv_retrieval_types[2]:
					optimal_estimation
					nested_sampling
	
	Argument Group Switches:
		--::
			All following arguments are arguments to this program (does not need to be set initially)
	
		--archnemesis::
			All following arguments will be passed to the archnemesis invocation (before choice of retrieval engine)
	
		--optimal_estimation::
			All following arguments will be passed to the optimal estimation retrieval engine of archnemesis (when used)
	
		--nested_sampling::
			All following arguments will be passed to the nested sampling retrieval engine of archnemesis (when used)
	
		--fortran_nemesis::
			All following arguments will be passed to the fortran nemesis invocation
	
		NOTE: Arguments are passed to the specified argument group until 
				another argument group is set. Initially, the "this program" 
				argument group is set.
				
				E.g:
				```
				${script_name} <path> --program_arg_1                      
					--archnemesis:: --an_arg_1 --an_arg_2                  
					--optimal_estimation:: on_arg_1                        
					--:: --program_arg_2
				```

## Directory Layout ##

### top-level ###

./example  : contains an example that can be re-built by [INSERT REBUILD SCRIPT INSTRUCTIONS]

./LOCAL    : this directory is excluded from `git`, it is intended to hold user cross validation retrievals if those are required.

### A cross validation directory ###

./original_inputs : the input files for the retrieval to use for cross validation. These will be copied to the different "./retrieval/**" directories as required.

  - /hdf5   : HDF5 input files
  
  - /legacy : LEGACY input files
  
  - /shared : input files shared between HDF5 and LEGACY (e.g. *.dat files)

./retrievals : holds nested folders that contain individual retrieval runs.

  - /fortran_nemesis/optimal_estimation : retrieval performed with FORTRAN-NEMESIS using Optimal Estimation.
  
  - /archnemesis_hdf5 : retrievals that use HDF5 input files
  
    - /nested_sampling : retrievals performed with Nested Sampling

    - /optimal_estimation : retrievals performed with Optimal Estimation

  - /archnemesis_legacy : retrievals that use LEGACY input files
  
    - /nested_sampling : retrievals performed with Nested Sampling

    - /optimal_estimation : retrievals performed with Optimal Estimation