
function debug_var(){
	local -n vin="$1"
	if [ "${DEBUG:-${FALSE}}" -eq "${TRUE}" ]; then
		_str="`declare -p astr 2>/dev/null`"
		if [ "${str:0:10}" == 'declare -a' ]; then 
			print_array "${!vin}" '    ' 'DEBUG: '
		else
			echo "DEBUG: ${!vin}=\"${vin}\""
		fi
	fi
}

function print_array(){
	local -n _array="$1"
	local _indent="${2:-    }"
	local _line_prefix="${3:-}"
	local _prefix_first_line="${4:-${TRUE}}"
	local _prefix_subsequent_lines="${5:-${TRUE}}"
	
	if [ "${_prefix_first_line}" -eq "${TRUE}" ]; then
		echo "${_line_prefix}${!_array}[${#_array[@]}]:"
	else
		echo "${!_array}[${#_array[@]}]:"
	fi
	for _item in "${_array[@]}"; do
		if [ "${_prefix_subsequent_lines}" -eq "${TRUE}" ]; then
			echo "${_line_prefix}${_indent}${_item}"
		else
			echo "${_indent}${_item}"
		fi
	done
}

function array_filter_out_directories(){
	local -n _array="$1"
	local -a _temp=("${_array[@]}")
	
	_array=()
	for _item in "${_temp[@]}"; do
		if [ -d "${_item}" ]; then
			continue
		fi
		_array["${#_array[@]}"]="${_item}"
	done
}


function exec_and_print_array_cmd(){
	# NOTE this cannot deal with pipes or redirects, it just does a single command
	echo "$@"
	
	"$@" # actually run the command
	
	return $?
}

function any_item_in_array(){
	local -n array="$1"
	local -a items=("${@:2}")
	
	for item in "${items[@]}"; do
		for element in "${array[@]}"; do
			#echo "item=${item}"
			#echo "element=${element}"
			if [ "${item}" == "${element}" ]; then
				return "${TRUE}"
			fi
		done
	done

	return "${FALSE}"
}