

TRUE="0"
FALSE="1"

declare -a cv_targets=('archnemesis_hdf5' 'archnemesis_legacy' 'fortran_nemesis')
declare -a cv_input_types=('hdf5' 'legacy')
declare -a cv_executable_types=('archnemesis' 'fortran_nemesis')
declare -a cv_retrieval_types=('optimal_estimation' 'nested_sampling')


declare -A cv_map_target_to_input_type=(
	[archnemesis_hdf5]='hdf5'
	[archnemesis_legacy]='legacy'
	[fortran_nemesis]='legacy'
)

declare -A cv_map_target_to_executable_type=(
	[archnemesis_hdf5]='archnemesis'
	[archnemesis_legacy]='archnemesis'
	[fortran_nemesis]='fortran_nemesis'
)

declare -A cv_map_target_to_retrieval_type_arrs=(
	[archnemesis_hdf5]="nested_sampling optimal_estimation"
	[archnemesis_legacy]="nested_sampling optimal_estimation"
	[fortran_nemesis]="optimal_estimation"
)