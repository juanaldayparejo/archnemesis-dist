#!/bin/bash
set -o pipefail # so pipes fail as a whole

script_path="$0"
script_name="${script_path##*/}"
script_dir="${script_path%/*}"

source "${script_dir}/_constants.sh"
source "${script_dir}/_functions.sh"


declare cross_validation_dir
declare -a skip
declare -a program_args
declare -a archnemesis_args #=($2)
declare -a optimal_estimation_args #=(--write_itr $3)
declare -a nested_sampling_args #=($4)
declare -a fortran_nemesis_args

function parse_arg_groups(){
	local -n program_args_out=$1
	local -n archnemesis_args_out=$2
	local -n optimal_estimation_args_out=$3
	local -n nested_sampling_args_out=$4
	local -n fortran_nemesis_args_out=$5
	
	shift 5
	
	local -n target_args="${!program_args_out}"

	while (( "$#" )) do
		case "$1" in
			--::)
				local -n target_args="${!program_args_out}"
				;;
			--archnemesis::)
				local -n target_args="${!archnemesis_args_out}"
				;;
			--optimal_esimation::)
				local -n target_args="${!optimal_estimation_args_out}"
				;;
			--nested_sampling::)
				local -n target_args="${!nested_sampling_args_out}"
				;;
			--fortran_nemesis::)
				local -n target_args="${!fortran_nemesis_args_out}"
				;;
			-*:)
				echo "ERROR: Malformed argument group specifier '$1'"
				usage
				exit 1
				;;
			*)
				target_args["${#target_args[@]}"]="$1"
				;;
		esac
		shift
	done
}

function usage(){
	cat <<- EOF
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
		            `print_array cv_input_types      '    ' '            ' "${FALSE}" "${TRUE}"`
		            `print_array cv_executable_types '    ' '            ' "${FALSE}" "${TRUE}"`
		            `print_array cv_retrieval_types  '    ' '            ' "${FALSE}" "${TRUE}"`
		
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
		          \`\`\`
		          ${script_name} <path> --program_arg_1                      
		              --archnemesis:: --an_arg_1 --an_arg_2                  
		              --optimal_estimation:: on_arg_1                        
		              --:: --program_arg_2
		          \`\`\`
	EOF
}


function parse_program_args(){
	local -n cv_dir="$1"
	local -n _skip="$2"
	shift 2
	
	local p=0
	local np=1
	local -a pos_args
	
	while (( "$#" )) do
		case "$1" in
			-h | --help)
				usage
				exit 0
				;;
			-s | --skip)
				#echo "${2:0:1}"
				j=0
				while (( 1 )); do
					if [ -n "$2" ] && [ "${2:0:1}" != "-" ]; then
						_skip["${#_skip[@]}"]="$2"
						shift
					else
						break
					fi
				done
				;;
			*)
				echo "${#pos_args[@]}  ${np}"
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
	
	
	# unpack positionals
	cv_dir="${pos_args[0]}"
	
	if [ -z "${cv_dir}" ]; then
		echo "ERROR: First argument must be the path the directory containing the cross-validation to run"
		usage
		exit 1
	fi
	
	echo "# ARGUMENTS #"
	echo "    ${!cv_dir}=${cv_dir}"
	echo "    ${!_skip}=${_skip}"
	echo "#-----------#"
}


parse_arg_groups program_args archnemesis_args optimal_estimation_args nested_sampling_args fortran_nemesis_args "$@"

parse_program_args cross_validation_dir skip "${program_args[@]}"

echo "program_args[@]=${program_args[@]}"
echo "archnemesis_args[@]=${archnemesis_args[@]}"
echo "optimal_estimation_args[@]=${optimal_estimation_args[@]}"
echo "nested_sampling_args[@]=${nested_sampling_args[@]}"
echo "fortran_nemesis_args[@]=${fortran_nemesis_args[@]}"



if [ -z "${cross_validation_dir}" ]; then
	echo "Must pass directory to reset cross validation runs."
	exit 1
else
	if [ ! -d "${cross_validation_dir}" ]; then
		echo "Cross validation directory '${cross_validation_dir}' must exist and must be a directory, exiting..."
		exit 1
	fi
fi

source "${script_dir}/_set_original_input_vars.sh"
source "${script_dir}/_get_cv_dirs.sh"


orig_dir="${PWD}"
for cv_dir in "${cv_dirs[@]}"; do
	cv_input_type="${cv_map_dir_to_input_type[${cv_dir}]}"
	cv_retrieval_type="${cv_map_dir_to_retrieval_type[${cv_dir}]}"
	cv_executable_type="${cv_map_dir_to_executable_type[${cv_dir}]}"
	echo "${cv_dir}"
	echo "    input:      ${cv_input_type}"
	echo "    retrieval:  ${cv_retrieval_type}"
	echo "    executable: ${cv_executable_type}"
	
	itr_file="${cv_dir}/${original_input_runname}.itr"
	
	if [ -e "${itr_file}" ]; then
		echo "Iteration file '${itr_file}' found, skipping this retrieval..."
		continue
	fi
	
	any_item_in_array skip "${cv_input_type}" "${cv_retrieval_type}" "${cv_executable_type}"
	do_skip="$?"
	if [ "${do_skip}" -eq "${TRUE}" ]; then
		echo "Skipping due to matching skip argument..."
		continue
	fi
	
	case "${cv_retrieval_type}" in
		optimal_estimation)
			declare retrieval_engine_arg="OptimalEstimation"
			declare -n retrieval_args="optimal_estimation_args"
			;;
		nested_sampling)
			declare retrieval_engine_arg="NestedSampling"
			declare -n retrieval_args="nested_sampling_args"
			;;
		*)
			echo "ERROR: Unknown retrieval type '${cv_retrieval_type}'"
			usage
			exit 1
			;;
	esac
	
	
	

	return_code="1"
	case "${cv_executable_type}" in
		archnemesis)
			log_file="${cv_dir}/out.log"
			cmd=(
				python3 -m archnemesis          \
					"${cv_dir}/${original_input_runname}" \
					"${archnemesis_args[@]}"    \
					"${retrieval_engine_arg}"   \
					"${retrieval_args[@]}"
			)
			
			exec_and_print_array_cmd "${cmd[@]}" 2>&1 | tee "${log_file}"
			
			return_code="$?"
			;;
		fortran_nemesis)
			cd "${cv_dir}"
			log_file="out.log"
			cmd=(Nemesis "${fortran_nemesis_args[@]}")
			
			echo -e "${original_input_runname}\n" | exec_and_print_array_cmd "${cmd[@]}" 2>&1 | tee "${log_file}"
			
			return_code="$?"
			cd "${orig_dir}"
			;;
		*)
			echo "ERROR: Unknown executable type '${cv_executable_type}', exiting..."
			usage
			exit 1
			;;
	esac
	
	if [ ! "${return_code}" -eq "${TRUE}" ]; then
		echo "Execution failed, removing *.itr file"
		rm "${itr_file}"
		exit 1
	fi
	
done