

import dataclasses as dc

from io import IOBase

import h5py

from archnemesis.enum import LblTableDataFormatEnum


@dc.dataclass(slots=True)
class LblTableState:
	fptr : None | IOBase | h5py.File = None
	data_format : LblTableDataFormatEnum = LblTableDataFormatEnum.UNDEFINED
	n_hdr_fields : int = 0
	nwave : int = 0
	npress : int = 0
	ntemp : int = 0
	fortran_record_byte_size : int  = 4
	
	@property
	def filename(self):
		if self.fptr is None:
			return None
		elif isinstance(self.fptr, IOBase):
			return self.fptr.name
		elif isinstance(self.fptr, h5py.File):
			return self.fptr.filename
		else:
			raise RuntimeError('Unknown file object type for LblTableState.file')