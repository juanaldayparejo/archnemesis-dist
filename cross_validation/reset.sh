#!/bin/bash

script_dir="${0%/*}"
script_name="${0##*/}"


function usage(){
	cat <<- EOF 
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
	EOF
}


function parse_args(){
	local -n _cross_validation_dir="$1"
	local -n _extra_archnemesis_args="$2"
	shift 2
	
	local p=0 # number of positional args found
	local np=1 # min number of positional args expected
	local mp=999 # max number of positional args expected
	local -a pos_args
	
	while (( "$#" )) do
		case "$1" in
			-h | --help)
				usage
				exit 0
				;;
			*)
				if [ "${#pos_args[@]}" -lt "${mp}" ]; then
					pos_args["${p}"]="$1"
					p=$((p+1))
				else
					echo "ERROR: Expected a maximum of ${mp} positional arguments but passed argument '$1' is not a keyword argument"
					usage
					exit 1
				fi
				;;
		esac
		shift
	done
	
	# check number of positionals
	if [ "${#pos_args[@]}" -lt "${np}" ] || [ "${#pos_args[@]}" -gt "${mp}" ]; then
		echo "ERROR: Expected between ${np} and ${mp} positional arguments, but ${#pos_args[@]} were passed"
		usage
		exit 1
	fi
	
	# unpack positionals
	_cross_validation_dir="${pos_args[0]}"
	_extra_archnemesis_args=("${pos_args[@]:1}")
	if [ -z "${_cross_validation_dir}" ]; then
		echo "ERROR: Second argument must be the path the directory containing the cross-validation to run"
		usage
		exit 1
	fi
	
	echo "# ARGUMENTS #"
	echo "    ${!_cross_validation_dir}=${_cross_validation_dir}"
	echo "    ${!_extra_archnemesis_args}=${_extra_archnemesis_args[@]}"
	echo "#-----------#"
}


function archnemesis_cmd(){
	echo "python3 -m archnemesis.Retrieval.Retrieval $@"
}

source "${script_dir}/_constants.sh"
source "${script_dir}/_functions.sh"

declare cross_validation_dir
declare -a extra_archnemesis_args


parse_args cross_validation_dir extra_archnemesis_args "$@"

if [ ! -d "${cross_validation_dir}" ]; then
	echo "Cross validation directory '${cross_validation_dir}' must exist and must be a directory, exiting..."
	exit 1
fi

source "${script_dir}/_set_original_input_vars.sh"
source "${script_dir}/_get_cv_dirs.sh"

echo "Determining original input type and files of cross validation."
echo "    original_input_type      =${original_input_type}"
echo "    original_input_main_file =${original_input_main_file}"
echo "    original_input_basename  =${original_input_basename}"
echo "    original_input_runname   =${original_input_runname}"
print_array original_input_files        '    ' '    '
print_array original_shared_input_files '    ' '    '

if [ "${original_input_type}" == "hdf5" ]; then
	:
elif [ "${original_input_type}" == "legacy" ]; then
	:
else
	echo "ERROR: Unknown original input type ${original_input_type}, exiting..."
	exit 1
fi

# --redirect_path '/home/d/dobinson/remote/nemesis_icegiants/archnemesis_neptune_gemini/reference_tables->./'
#archnemesis_convert_to_legacy_cmd=(python3 -m archnemesis.Retrieval.Retrieval "${nemesis_template_dir}/legacy/neptune.h5" -o convert_to_legacy)

declare -A input_main_file_exts=(
	[hdf5]='h5'
	[legacy]='inp'
)

echo "Removing any stale files and copying original inputs to cross-validation retrieval directories..."
for cv_dir in "${cv_dirs[@]}"; do
	cv_input_type="${cv_map_dir_to_input_type[${cv_dir}]}"
	cv_retrieval_type="${cv_map_dir_to_retrieval_type[${cv_dir}]}"
	echo "    ${cv_dir}"
	echo "        input:     ${cv_input_type}"
	echo "        retrieval: ${cv_retrieval_type}"
	
	# remove everything from directory
	rm -r "${cv_dir}"
	mkdir "${cv_dir}"
	
	for input_file in "${original_input_files[@]}"; do
		input_dest="${cv_dir}/${input_file#${original_input_folder}/}"
		input_dest_dir="${input_dest%/*}"

		mkdir -p "${input_dest_dir}"
		cp "${input_file}" "${input_dest}"
	done
		
	# remember the files we just copied
	shopt -s nullglob globstar
	declare -a cv_orig_input_files=("${cv_dir}/"**)
	shopt -u nullglob globstar
	array_filter_out_directories cv_orig_input_files
	#print_array cv_orig_input_files '    ' '    '
	
	# copy the shared files
	#cp "${original_shared_input_files[@]}" "${cv_dir}/"
	for input_file in "${original_shared_input_files[@]}"; do
		input_dest="${cv_dir}/${input_file#${original_input_shared}/}"
		input_dest_dir="${input_dest%/*}"

		mkdir -p "${input_dest_dir}"
		cp "${input_file}" "${input_dest}"
	done
	
	if [ "${cv_input_type}" != "${original_input_type}" ]; then
		echo "        CONVERTING FROM ${original_input_type} to ${cv_input_type}"
		
		# convert from the original input type to the new input type
		cmd=$(archnemesis_cmd "${cv_dir}/${original_input_runname}.${input_main_file_exts[${original_input_type}]}" -o "convert_to_${cv_input_type}" "${extra_archnemesis_args[@]}")
		
		# perform the conversion
		${cmd[@]} > "${cv_dir}/input_conversion.log" 2>&1
		if [ ! "$?" -eq "${TRUE}" ]; then
			echo "ERROR: Something went wrong when converting from ${original_input_type} to ${cv_input_type}, see '${cv_dir}/input_conversion.log' for details"
			exit 1
		fi
		
		# remove the original input files saved in the cv directory
		rm "${cv_orig_input_files[@]}"
	fi
	
done

