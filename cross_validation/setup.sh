#!/bin/bash

script_dir="${0%/*}"
script_name="${0##*/}"

source "${script_dir}/_constants.sh"
source "${script_dir}/_functions.sh"

function usage(){
	cat <<- EOF 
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
	EOF
}

function parse_args(){
	local -n _target_input="$1"
	local -n _cross_validation_dir="$2"
	shift 2
	
	local p=0 # number of positional args found
	local np=2 # number of positional args expected
	local -a pos_args
	
	while (( "$#" )) do
		case "$1" in
			-h | --help)
				usage
				exit 0
				;;
			*)
				if [ "${#pos_args[@]}" -lt "${np}" ]; then
					pos_args["${p}"]="$1"
					p=$((p+1))
				else
					echo "ERROR: Expected ${np} positional arguments but passed argument '$1' is not a keyword argument"
					usage
					exit 1
				fi
				;;
		esac
		shift
	done
	
	# check number of positionals
	if [ ! "${#pos_args[@]}" -eq "${np}" ]; then
		echo "ERROR: Expected ${np} positional arguments, but only ${#pos_args[@]} were passed"
		usage
		exit 1
	fi
	
	# unpack positionals
	_target_input="${pos_args[0]}"
	_cross_validation_dir="${pos_args[1]}"
	
	if [ -z "${_target_input}" ]; then
		echo "ERROR: First argument must be the path to the main input file of the retrieval to cross validate"
		usage
		exit 1
	fi
	if [ -z "${_cross_validation_dir}" ]; then
		echo "ERROR: Second argument must be the path the directory containing the cross-validation to run"
		usage
		exit 1
	fi
	
	echo "# ARGUMENTS #"
	echo "    ${!_target_input}=${_target_input}"
	echo "    ${!_cross_validation_dir}=${_cross_validation_dir}"
	echo "#-----------#"
}


declare target_input
declare cross_validation_dir

parse_args target_input cross_validation_dir "$@"


mkdir -p "${cross_validation_dir}"
if [ "$?" -eq "${FALSE}" ]; then
	echo "Could not directory to hold cross validation run '${cross_validation_dir}', exiting..."
	exit 1
fi

source "${script_dir}/_set_original_input_vars.sh"
source "${script_dir}/_get_cv_dirs.sh"

echo ""
echo "Creating directories to hold cross-validation"
for cv_dir in "${cv_dirs[@]}"; do
	mkdir -p "${cv_dir}"
	echo "    ${cv_dir}"
	echo "        input:     ${cv_map_dir_to_input_type[${cv_dir}]}"
	echo "        retrieval: ${cv_map_dir_to_retrieval_type[${cv_dir}]}"
done


target_parent_dir="${target_input%/*}"
target_basename="${target_input%.*}"
target_input_ext="${target_input##*.}"
#echo "target_input      =${target_input}"
#echo "target_parent_dir =${target_parent_dir}"
#echo "target_basename   =${target_input%.*}"

echo ""
echo "Collecting input files..."
# If we are given a *.h5 file, populate the "original/hdf5" and "original/shared" folder
if [ "${target_input_ext}" == "h5" ]; then
	echo "Using HDF5 input files"
	
	declare -a target_input_files=(
		"${target_input}"
	)
	
	declare target_input_destination="${original_input_hdf5}"
	
elif [ "${target_input_ext}" == 'inp' ]; then
	echo "Using LEGACY input files"
	
	declare -a candidate_input_files=(
		"${target_parent_dir}/aerosol.ref"
		"${target_parent_dir}/fcloud.ref"
		"${target_parent_dir}/parah2.ref"
		"${target_basename}".{inp,ref,spx,sol,vpf,fla,fil,cia,sha,set,err,lls,kls,xsc}
	)
	
	#shopt -s nullglob
	declare -a target_input_files
	for _file in "${candidate_input_files[@]}"; do
		if [ -e "${_file}" ]; then
			target_input_files["${#target_input_files[@]}"]="${_file}"
		else
			echo "WARNING: Could not find expected LEGACY input file '${_file}'"
		fi
	done
	
	
	declare target_input_destination="${original_input_legacy}"
	
	
else
	echo "UNKNOWN input file type for '${target_input}', exiting..."
	exit 1
fi


shopt -s nullglob
shopt -s globstar
declare -a candidate_shared_input_files=(
	"${target_basename}.apr"
	"${target_parent_dir}/"**/*.{dat,lta,kta}
)
shopt -u globstar
shopt -u nullglob
declare -a unwanted_shared_paths=(
	"${target_parent_dir}/chains"
)

# filter out paths we do not want
declare -a shared_input_files
for _file in "${candidate_shared_input_files[@]}"; do
	_keep_file="${TRUE}"
	for _unwanted_path in "${unwanted_shared_paths[@]}"; do
		if [ "${_file::${#_unwanted_path}}" == "${_unwanted_path}" ]; then
			_keep_file="${FALSE}"
			break
		fi
	done
	
	if [ "${_keep_file}" -eq "${TRUE}" ]; then
		shared_input_files["${#shared_input_files[@]}"]="${_file}"
	fi
done


echo ""
echo "Writing input files to sub-directories in cross-validation directory '${original_input_parent}'..."
echo "  target inputs:"
for _file in "${target_input_files[@]}"; do
	echo "    ${_file}"
	_file_dest="${target_input_destination}/${_file#${target_parent_dir}/}"
	mkdir -p "${_file_dest%/*}"
	cp "${_file}" "${_file_dest}"
done

echo "  shared inputs:"
for _file in "${shared_input_files[@]}"; do
	echo "    ${_file}"
	_file_dest="${original_input_shared}/${_file#${target_parent_dir}/}"
	echo "      ${_file_dest}"
	mkdir -p "${_file_dest%/*}"
	cp "${_file}" "${_file_dest}"
done
