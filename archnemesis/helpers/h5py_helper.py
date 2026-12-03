
import dataclasses as dc
from typing import Callable, Any, Literal, NamedTuple, Self, Type
import textwrap
from pathlib import Path

import h5py
import numpy as np

import archnemesis.cfg.logs as logging
_lgr = logging.getLogger(__name__)
_lgr.setLevel(logging.WARN)


class VirtualSourceInfo(NamedTuple):
    src_name : str
    src_file : str
    src_grp : str

class VirtualDsetTarget(NamedTuple):
    file : str # path to file within filesystem
    path : str # Full path to dataset within HDF5 file
    shape : tuple[int,...] # numpy shape
    dtype : np.dtype # numpy dtype
    attrs : dict[str,Any] = dict() # Dataset attributes

class VirtualGroupTarget(NamedTuple):
    vdset_targets : list[VirtualDsetTarget]
    vsub_grps : dict[str, Self]
    vattrs : dict[str,Any]

class HDF5Printer:
    def __init__(
            self, 
            path_mode : Literal['indent', 'full_paths'] = 'indent',
            show_dataset_values : bool = True,
            show_attributes : bool = True,
    ):
        self.path_mode = path_mode
        self.show_dataset_values = show_dataset_values
        self.show_attributes = show_attributes
        self.indent_1 = ' |  '
        self.indent_2 = ' |- '
        self.indent_3 = '    '

    def print_file(self, fpath : str | Path):
        with h5py.File(fpath, 'r') as f:
            f.visititems(self)

    def __call__(self, name_tail : str, item : h5py.Group | h5py.Dataset):
        if self.path_mode == 'indent':
            level = name_tail.count('/')
            name_last = name_tail.rsplit('/', 1)[-1]
            
            item_str = ''
            if isinstance(item, h5py.Group):
                item_type = 'Group'
            else:
                if self.show_dataset_values:
                    item_type = f'Dataset[{item.shape}, {item.dtype}] = \n{textwrap.indent(str(item[tuple()]), (self.indent_1*(level+1)+self.indent_3))}'
                else:
                    item_type = f'Dataset[{item.shape}, {item.dtype}]'
            
            if self.show_attributes and len(item.attrs) > 0:
                item_str = (
                    item_type
                    + f'\n{self.indent_1*(level+1)+self.indent_3}## ATTRIBUTES ##'
                    + '\n' + textwrap.indent('\n'.join((f'{k} : {v}' for k,v in item.attrs.items())), (self.indent_1*(level+1)+2*self.indent_3))
                    + f'\n{self.indent_1*(level+1)+self.indent_3}## ---------- ##'
                    + f'\n{self.indent_1*(level+1)}'
                )
            else:
                item_str = item_type + f'\n{self.indent_1*(level+1)}'
            
            print(f'{self.indent_1*level}{self.indent_2}{name_last} : {item_str}')
        
        elif self.path_mode == 'full_paths':
            item_type = 'Group' if isinstance(item, h5py.Group) else f'Dataset[{item.shape}, {item.dtype}] = \n{textwrap.indent(str(item[tuple()]), " "*(len(name_tail)+6))}'
            
            item_str = ''
            if isinstance(item, h5py.Group):
                item_type = 'Group'
            else:
                if self.show_dataset_values:
                    item_type = f'Dataset[{item.shape}, {item.dtype}] = \n{textwrap.indent(str(item[tuple()]), " "*(len(name_tail)+6))}'
                else:
                    item_type = f'Dataset[{item.shape}, {item.dtype}]'
            
            if self.show_attributes and len(item.attrs) > 0:
                item_str = (
                    item_type
                    + f'\n{" "*(len(name_tail)+6)}## ATTRIBUTES ##'
                    + '\n' + textwrap.indent('\n'.join((f'{k} : {v}' for k,v in item.attrs.items())), " "*(len(name_tail)+(6+4)))
                    + f'\n{" "*(len(name_tail)+6)}## ---------- ##'
                )
            else:
                item_str = item_type
            
            print(f'{name_tail} : {item_str}')
        
        else:
            raise ValueError(f'Unknown mode {self.path_mode=}')

class HDF5GetNonVirtualDatasets:
    def __init__(self):
        self.non_virtual_dataset_list = []

    def __call__(self, name_tail : str, item : h5py.Group | h5py.Dataset):
        if isinstance(item, h5py.Group): # Don't care about groups
            return
        
        if not item.is_virtual:
            self.non_virtual_dataset_list.append(item.name)

def ensure_grp(
        grp : h5py.Group, 
        name: str, 
        attrs : None | dict[str,Any] = None, 
        **kwargs
) -> h5py.Group:
    """
        Return `name` sub-group of `grp`, create `name` sub-group if it does not already exist
    """
    create_group_flag = True
    if name in grp.keys():
        group = grp[name]
        if not isinstance(group, h5py.Group):
            del grp[name]
        else:
            create_group_flag = False
    
    if create_group_flag:
        group = grp.create_group(name, **kwargs)
    
    if attrs is not None:
        for attr, value in attrs.items():
            if attr in group.attrs and group.attrs[attr] == value:
                continue
            group.attrs[attr] = value
    return group

def get_dataset(
        grp : h5py.Group,
        name : str,
        defaults : dict[str, Any] = {},
        on_is_not_dataset : Literal['ignore', 'warn','error'] = 'error',
        on_missing : Literal['ignore', 'warn','error'] = 'ignore',
) -> h5py.Dataset:
    """
        Return `name` dataset of `grp` if dataset does not exist, create it with passed arguments
    """
    if name in grp.keys():
        dset = grp[name]
        if isinstance(dset, h5py.Dataset):
            return dset
        else:
            match on_is_not_dataset:
                case 'ignore':
                    _lgr.debug(f'Item "{name}" of group "{grp.name}" in HDF5 file "{grp.file.filename}" is type "{type(dset)}" not "{h5py.Dataset}". Returning object anyway.')
                    return dset
                case 'warn':
                    _lgr.warning(f'Item "{name}" of group "{grp.name}" in HDF5 file "{grp.file.filename}" is type "{type(dset)}" not "{h5py.Dataset}". Returning object anyway.')
                    return dset
                case _:
                    raise TypeError(f'Item "{name}" of group "{grp.name}" in HDF5 file "{grp.file.filename}" is type "{type(dset)}" not "{h5py.Dataset}".')
    
    match on_missing:
        case 'ignore':
            _lgr.debug(f'No item "{name}" of group "{grp.name}" in HDF5 file "{grp.file.filename}", creating and returning a default dataset')
            return grp.create_dataset(name, **defaults)
        case 'warn':
            _lgr.warning(f'No item "{name}" of group "{grp.name}" in HDF5 file "{grp.file.filename}", creating and returning a default dataset')
            return grp.create_dataset(name, **defaults)
        case _:
            raise KeyError(f'No item "{name}" of group "{grp.name}" in HDF5 file "{grp.file.filename}".')

def ensure_dataset(
        grp : h5py.Group, 
        name : str, 
        attrs : None | dict[str,Any] = None, 
        extend : None | Literal['stack'] | int = None, 
        **kwargs
) -> h5py.Dataset:
    """
        Return `name` dataset of `grp`, if dataset already exists remove it and re-create it with passed arguments. If `extend` is not None, either stack or extend the data in the dataset.
        
        ## ARGUMENTS ##
            extend : None | Literal['stack'] | int = None
                Should we extend the dataset instead of overwriting it? 
                If `extend` == 'stack', will stack along a new 0th axis if existing data and new data 
                are the same shape, otherwise will assume that the 0th axis is the axis to stack along,
                and other axes must be the same between old data and new data.
                If `extend` is an integer, will extend along that axis, shape of old and new data must
                be the same along other axes.
    """
    old_data = None
    del_flag = False
    
    data = kwargs.pop('data', None)
    
    
    if extend:
        if extend != 'stack' or not isinstance(extend, int):
            raise ValueError(f'h5py_helper.ensure_dataset(...) `extend` must be one of {{{None}, "stack", {int} instance}}, not "{extend}".')
    
    if name in grp.keys():
        del_flag = True
        if extend:
            old_data = grp[name][tuple()]
        
    
    
    
    if extend:
        if data is None: # if no new data, just keep old data
            data = old_data
        else: # otherwise, must stack or extend.
            if extend == 'stack':
                if old_data.ndim == data.ndim:
                    assert all(s0==s1 for s0,s1 in zip(old_data.shape, data.shape)), \
                        f"When extending via 'stack', if old data and new data have the same number of dimensions, they must also must have the same shape but have {old_data.shape=} {data.shape=}"
                    data = np.stack((old_data, data),axis=0)
                elif old_data.ndim == (data.ndim+1):
                    assert all(s0==s1 for s0,s1 in zip(old_data.shape[1:], data.shape)), \
                        f"When extending via 'stack', if old data has one more dimension than new data, the 0th dimension is assumed to be stacked along so the last dimensions of old data must have the same shape as new data but have {old_data.shape=} {data.shape=}"
                    data = np.stack((*old_data, data), axis=0)
                else:
                    raise ValueError(f"When extending via 'stack', old data must have the same or one more dimensions than new data but have {old_data.shape=} {data.shape=}")
                
            elif isinstance(extend, int):
                assert old_data.ndim == data.ndim, \
                    f"When `extend` is an integer, old data and new data must have same number of dimensions but have {old_data.ndim=} {data.ndim=}"
                assert all(s0 == s1 for i, (s0,s1) in enumerate(zip(old_data.shape, data.shape)) if i!=extend), \
                    f"When `extend` is an integer, old data and new data must have the same shape along all dimensions except the specified one but have {extend=} {old_data.shape=} {data.shape=}"
                
                new_shape = tuple(s0 if i != extend else (s0+s1) for i, (s0,s1) in enumerate(zip(old_data.shape, data.shape)))
                new_data = np.empty(new_shape, dtype=np.promote_types(old_data.dtype, data.dtype))
                
                new_data[tuple(slice(0,s) for s in old_data.shape)] = old_data
                new_data[tuple(slice(0,s1) if i != extend else slice(s0,s0+s1) for i, (s0,s1) in enumerate(zip(old_data.shape, data.shape)))] = data
                
                data = new_data
            else:
                raise ValueError(f'h5py_helper.ensure_dataset(...) `extend` must be one of {{{None}, "stack", {int} instance}}, not "{extend}".')
                
    if del_flag:
        del grp[name]
    
    dset = grp.create_dataset(name, data=data, **kwargs)
    
    if attrs is not None:
        for attr, value in attrs.items():
            if attr in dset.attrs and dset.attrs[attr] == value:
                continue
            dset.attrs[attr] = value
    
    return dset

def retrieve_data(
        h5py_file : h5py.File | h5py.Group,
        item_path : str,
        mutator : Callable[[Any], Any] = lambda x: x, # default is identity function
        default : Any = None,
) -> Any:
    """
        Retrieves `item_path` data from `h5py_file`, passing it through the `mutator` callable as it does so.
        Makes it easier to ensure we return a certain type from this function but also enables the
        setting of a `default` value for cases where `item_path` is not present in `h5py_file`.
    """
    if item_path in h5py_file and h5py_file[item_path].shape is not None:
        return mutator(h5py_file[item_path][tuple()])
    else:
        _lgr.warning(f'When reading file "{h5py_file.filename}", could not find element "{item_path}" setting returned value to "{default}"', stacklevel=2)
        return default


def store_data(
        h5py_file : h5py.File | h5py.Group,
        item_path : str,
        data : Any,
        dtype = None, # will guess data type
) -> None:
    r"""
        Stores `data` at `item_path` in `h5py_file`. Values of "None" create an empty dataset
        
        Regex replacement for previous version "(\w*?)\.create_dataset\(('.*?'),\s*data\s*=\s*(.*)\)" -> "h5py_helper.store_data($1, $2, $3)"
    """
    #f.create_dataset('Retrieval/Output/OptimalEstimation/NX',data=self.NX)
    
    if dtype is None:
        dtype = float
        if issubclass(type(data), np.ndarray):
            dtype = data.dtype
        elif isinstance(data, (int, np.integer)):
            dtype = int
        elif isinstance(data, (bool, np.bool_)):
            dtype = bool
        elif isinstance(data, (str, np.str_, np.character)):
            dtype = h5py.string_dtype()
        
    
    if item_path not in h5py_file:
        
        if data is not None:
            return h5py_file.create_dataset(item_path, data=data, dtype=dtype)
        else:
            return h5py_file.create_dataset(item_path, shape=None, dtype=dtype)
    
    if data is not None:
        dset = h5py_file[item_path]
        dset[tuple()] = data
        return dset
    else:
        del h5py_file[item_path]
        return h5py_file.create_dataset(item_path, shape=None, dtype=dtype)


def read(
        h5py_file : h5py.File | h5py.Group,
        obj_type : Type,
        item_path : str,
        *,
        attrs : None | tuple[str,...] = None,
        mutators : None | dict[str,Callable[[Any],Any]] = None,
        defaults : None | dict[str,Any] = None,
) -> Any:
    """
        Read an object of type `obj_type` from `h5py_file` by reading all non-callable attributes of `obj` from `h5py_file` at `item_path`
        
        ## Arguments ##
        
            h5py_file : h5py.File | h5py.Group
                The HDF5 file or group to read from
            
            obj_type : Type
                The class of object to read.
            
            item_path : str
                The path to the object in the group or file
            
            attrs : None | tuple[str,...] = None
                If not `None` is a list of attributes to read into the object.
                Otherwise will try to infer attributes.
            
            mutators : None | dict[str,Callable[[Any],Any]] = None
                If not `None` is a dictionary of mutators to pass found values of `attrs`
                through before assigning to object.
            
            defaults : None | dict[st,Any] = None
                If not `None` should be an dictionar` that has default values for attributes
                that are not present in the HDF5 file. If `None` will throw an error if attributes are missing.
    """
    if attrs is None:
        if issubclass(obj_type, tuple):
            if hasattr(obj_type, '_fields'):
                # `obj_type` is a NamedTuple class
                attrs = obj_type._fields
            else:
                # `obj_type` is a tuple so just yank out values directly
                pass
        elif dc.is_dataclass(obj_type):
            attrs = tuple(x.name for x in dc.fields(obj_type))
        elif hasattr(obj_type, '__slots__'):
            # Assume the slots are what we want
            attrs = obj_type.__slots__
        else:
            # we need to be told the attributes
            raise AttributeError(f'Cannot get attributes of {obj_type} for reading from HDF5 file')
    
    obj_kwargs = {}
    
    grp = h5py_file[item_path]
    
    for attr in attrs:
        if not attr in grp:
            if defaults is None:
                raise KeyError(f'When reading object of type {obj_type} from {h5py_file.filename}::{h5py_file.name}. Item {attr} was not found')
            elif not attr in defaults:
                raise AttributeError(f'When reading object of type {obj_type} from {h5py_file.filename}::{h5py_file.name}. Item {attr} was not found and is not present in defaults')
            else:
                obj_kwargs[attr] = defaults[attr]
        else:
            
            if grp[attr].shape is None:
                value = None
            else:
                value = grp[attr][tuple()]
            
            if mutators is not None and attr in mutators:
                value = mutators[attr](value)
            
            obj_kwargs[attr] = value
        
    return obj_type(**obj_kwargs)
        
        
def write(
        h5py_file : h5py.File | h5py.Group,
        obj : Any,
        item_path : str,
        *,
        attrs : None | tuple[str,...] = None,
        metadata : dict[str, dict[str,Any]] = dict(), # Any keys in this that are not in `attrs` that has a 'default' entry in `metadata` will use that value, if they do not have a 'default' entry will throw an error
):
    """
        Writes `obj` to `h5py_file` by writing all non-callable attributes of `obj` to the `h5py_file` at `item_path`
        
        
        ## Arguments ##
        
            attrs : None | tuple[str,...] = None
                A tuple of attributes of `obj` to be written to the file. If `None` will infer `attrs` from `obj`.
        
            metadata : dict[str, dict[str,Any]] = dict()
                A dictionary of metadata for each attribute, if the 'default' key is present will use that value if `attr` is not present in `attrs`
                otherwise an `attr` that is not in `attrs` will throw an error. Other keys will be passed to the HDF5 file as attributes for the `attr`
                being saved.
                
                Common keys:
                    
                    * 'default' - If `attr` is not present in `attrs`, use this value
                    * 'unit' - Unit of `attr`
                    * 'title' - A short descriptive title for `attr`
                    * 'type' - A description of the type of object `attr` represents
        
        ## Example ##
            import h5py_helper
            from typing import NamedTuple
            
            class Point(NamedTuple):
                x : float
                y : float
                description : str
            
            origin = Point(0,0)
            
            h5py_helper.write('origin.h5', origin, '/origin', defaults={'description' : origin or a coord system})
    """
    
    if attrs is None: # Try and get attributes of `obj` if we are not given them
        if hasattr(obj, '_fields'):
            # Assume it is like a NamedTuple
            attrs = obj._fields
        elif hasattr(obj, '__dataclass_fields__'):
            # Assume it is like a dataclass
            attrs = tuple(x.name for x in obj.__dataclass_fields__)
        elif hasattr(obj, '__slots__'):
            # Assume the `__slots__` have the attributes we want
            attrs = obj.__slots__
        else:
            # Finally, just try and rip the values out via `vars`
            try:
                attrs = tuple(vars(obj).keys())
            except Exception as e:
                raise AttributeError('Cannot get attribute of object for writing to HDF5 file') from e
    
    for attr in attrs:
        attr_path = f'{item_path}/{attr}'
        meta = metadata.get(attr, dict())
        
        dset = store_data(h5py_file, attr_path, getattr(obj, attr))
        for k,v in meta.items():
            if k =='default':
                continue
            dset.attrs[k] = v
        
    for attr, meta in metadata.items():
        if attr not in attrs:
            if 'default' in v:
                attr_path = f'{item_path}/{attr}'
                dset = store_data(h5py_file, attr_path, meta['default'])
                for k,v in meta.items():
                    if k =='default':
                        continue
                    dset.attrs[k] = v
            else:
                raise AttributeError(f'Expected attribute "{attr}" when writing HDF5 file, but {obj=} has no such attribute and no default value provided.')
    


if __name__=='__main__':
    import sys
    import argparse as ap
    
    
    def parse_bool(s : list[str]):
        if len(s) > 1:
            return None, bool
        return s[0] == 'T' or s[0] == '1', bool
        
    def parse_bool_arr(s : list[str]):
        return np.array([(x == 'T' or x=='1') for x in s], dtype=bool), bool
    
    def parse_int(s : list[str]):
        if len(s) > 1:
            return None, int
        return int(s[0]), int
        
    def parse_int_arr(s : list[str]):
        return np.array([int(x) for x in s], dtype=int), int
    
    def parse_float(s : list[str]):
        if len(s) > 1:
            return None, float
        return float(s[0]), float
    
    def parse_float_arr(s : list[str]):
        return np.array([float(x) for x in s], dtype=float), float
    
    def parse_str(s : list[str]):
        if len(s) > 1:
            return None, h5py.string_dtype()
        return s[0], h5py.string_dtype()
    
    def parse_str_arr(s : list[str]):
        return s, h5py.string_dtype()
    
    type_parsers = {
        'bool' : parse_bool,
        'bool[]': parse_bool_arr,
        'int' : parse_int,
        'int[]': parse_int_arr,
        'float' : parse_float,
        'float[]' : parse_float_arr,
        'str' : parse_str,
        'str[]' : parse_str_arr
    }
    
    parser = ap.ArgumentParser(description='Quick and dirty method to alter values in HDF5 files')
    
    parser.add_argument('hdf5_path', type=Path, help='Path to HDF5 file to alter')
    parser.add_argument('dset_path', type=str, help='Path to the dataset to alter')
    parser.add_argument('value', type=str, nargs='+', help='Value to update dataset to', default=[])
    parser.add_argument('-t', '--type', choices=tuple(type_parsers.keys()), help='Type to cast value (and new dataset) to, if not present will assume same type as original dataset. Required if dataset does not already exist', default=None)
    
    args = parser.parse_args(sys.argv[1:])
    
    print('## ARGUMENTS ##')
    for k,v in vars(args).items():
        print(f'    {k} : {v}')
    print('###############')
    
    dtype = None
    with h5py.File(args.hdf5_path, 'a') as f:
        if args.dset_path not in f:
            if args.type is None:
                print(f'ERROR: "{args.dset_path}" does not already exist in HDF5 file "{args.hdf5_path}", therefore must supply a `type` argument')
                print('')
                parser.print_help()
                sys.exit(1)
        else:
            if args.type is None:
                prev = f[args.dset_path][tuple()]
                arr = False
                dtype = type(prev)
                if isinstance(prev, np.ndarray):
                    arr = True
                    dtype = prev.dtype
                
                if issubclass(dtype, (bool, np.bool_)):
                    args.type = 'bool' + ('[]' if arr else '')
                if issubclass(dtype, (int, np.integer)):
                    args.type = 'int' + ('[]' if arr else '')
                elif issubclass(dtype, (float, np.floating)):
                    args.type = 'float' + ('[]' if arr else '')
                elif issubclass(dtype, (str, np.character, np.dtype('T'), h5py.string_dtype())):
                    args.type = 'str' + ('[]' if arr else '')
                else:
                    print(f'ERROR: Cannot infer type for {args.hdf5_path}[{args.dtype_path}] value {prev}')
                    print()
                    parser.print_help()
                    sys.exit(1)
            del f[args.dset_path]
        
        args.value, dtype = type_parsers.get(args.type, lambda x: None)(args.value)
        if args.value is None:
            print(f'ERROR: Could not parse value "{args.value}" as type "{args.type}"')
            print()
            parser.print_help()
            sys.exit(1)
        
        store_data(
            f,
            args.dset_path,
            args.value,
            dtype = dtype,
        )
    