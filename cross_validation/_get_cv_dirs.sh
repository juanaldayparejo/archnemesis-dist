


if [ -z "${cross_validation_dir}" ]; then
	echo "_get_cv_dirs.sh requires variable 'cross_validation_dir' be valid and non-empty"
	exit 1
fi

declare -a cv_dirs
declare -A cv_map_dir_to_input_type
declare -A cv_map_dir_to_retrieval_type
declare -A cv_map_dir_to_executable_type

i=0
for cv_target in "${cv_targets[@]}"; do
	declare input_type="${cv_map_target_to_input_type["${cv_target}"]}"
	declare -a retrieval_type_arr=(${cv_map_target_to_retrieval_type_arrs[${cv_target}]})
	for retrieval_type in "${retrieval_type_arr[@]}"; do
		#echo "${cv_target}/${retrieval_type} input_type ${input_type} retrieval_type ${retrieval_type}"
		cv_dir="${cross_validation_dir}/retrievals/${cv_target}/${retrieval_type}"
		cv_dirs[$i]="${cv_dir}"
		cv_map_dir_to_executable_type["${cv_dirs[$i]}"]="${cv_map_target_to_executable_type["${cv_target}"]}"
		cv_map_dir_to_input_type["${cv_dirs[$i]}"]="${input_type}"
		cv_map_dir_to_retrieval_type["${cv_dirs[$i]}"]="${retrieval_type}"
		i=$((i+1))
	done
done
