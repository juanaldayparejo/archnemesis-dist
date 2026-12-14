

if [ -z "${cross_validation_dir}" ]; then
	echo "_set_original_input_vars.sh requires variable 'cross_validation_dir' be valid and non-empty"
	exit 1
fi

original_input_parent="${cross_validation_dir}/original_inputs"
original_input_hdf5="${original_input_parent}/hdf5"
original_input_legacy="${original_input_parent}/legacy"
original_input_shared="${original_input_parent}/shared"

original_input_type="unknown"
declare -a original_input_files
shopt -s nullglob globstar
declare -a original_shared_input_files=("${original_input_shared}/"**)
shopt -u nullglob globstar
array_filter_out_directories original_shared_input_files

original_input_main_file=""

shopt -s nullglob
if [ -d "${original_input_hdf5}" ]; then
	original_input_type='hdf5'
	original_input_folder="${original_input_hdf5}"
	original_input_main_file=("${original_input_folder}/"*.h5)
	
elif [ -d "${original_input_legacy}" ]; then
	original_input_type='legacy'
	original_input_folder="${original_input_legacy}"
	original_input_main_file=("${original_input_folder}/"*.inp)
fi
shopt -u nullglob

shopt -s nullglob globstar
declare -a original_input_files=("${original_input_folder}/"**)
shopt -u nullglob globstar

array_filter_out_directories original_input_files


original_input_basename="${original_input_main_file%.*}"
original_input_runname="${original_input_basename##*/}"


