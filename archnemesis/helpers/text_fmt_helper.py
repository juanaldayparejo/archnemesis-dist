
import numpy as np

def format_measurement(
		value : float, 
		error : float | tuple[float,float], # If a single value, error is symmetrical, if tuple have different + and - errors.
		unit : None | str = None,
		precision : int = 5, # number of places after the decimal point, need 7 extra for exponentiation
) -> str:
	"""
	
	"""
	# get common factor of 10 between value and error
	v_fac_10 = np.log10(np.abs(value)).astype(int)
	e_fac_10 = np.log10(np.abs(error)).astype(int)
	
	min_fac_10 = int(min(np.min(v_fac_10), np.min(e_fac_10)))
	max_fac_10 = int(max(np.max(v_fac_10), np.max(e_fac_10)))
	dif_fac_10 = max_fac_10 - min_fac_10
	
	if isinstance(error, float) or (isinstance(error, np.ndarray) and error.shape[0] == value.shape[0]):
		if dif_fac_10 > precision:
			fmt = f'{{:+{precision+7}.{precision}E}} +/- {{:{precision+7}.{precision}E}}'
			str = fmt.format(value, error)
		else:
			if np.abs(min_fac_10) < (precision-1):
				fmt = f'{{:+{dif_fac_10+4}.{dif_fac_10+1}f}} +/- {{:{dif_fac_10+2}.{dif_fac_10+1}f}}'
				str = fmt.format(value, error)
			else:
				fmt = f'({{:+{precision+3}.{precision}f}} +/- {{:{precision+2}.{precision}f}}) x10^({min_fac_10})'
				str = fmt.format(value/(10**min_fac_10), error/(10**min_fac_10))
	else:
		if dif_fac_10 > precision:
			fmt = f'{{:+{precision+7}.{precision}E}} +{{:{precision+7}.{precision}E}} -{{:{precision+7}.{precision}E}}'
			str = fmt.format(value, error[0], error[1])
		else:
			if np.abs(min_fac_10) < (precision-1):
				fmt = f'{{:+{dif_fac_10+4}.{dif_fac_10+1}f}} +{{:{dif_fac_10+2}.{dif_fac_10+1}f}} -{{:{dif_fac_10+2}.{dif_fac_10+1}f}}'
				str = fmt.format(value, error[0], error[1])
			else:
				fmt = f'({{:+{precision+3}.{precision}f}} +{{:{precision+2}.{precision}f}} -{{:{precision+2}.{precision}f}}) x10^({min_fac_10})'
				str = fmt.format(value/(10**min_fac_10), error[0]/(10**min_fac_10), error[1]/(10**min_fac_10))
	
	return str + ((' '+unit) if unit is not None else '')