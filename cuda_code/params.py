"""Python types for kernel parameters, one per C++ parameter type.

Each is `Annotated[X, convert]`: the editor checks that you pass an X, and at
launch `convert` turns it into what the C++ parameter expects (a device
pointer, a fixed-size integer, ...). Generated bindings in kernels/*.py use
these names; C_TYPES says which C++ type maps to which name.
"""

from typing import Annotated, Any

import cupy as cp
import numpy as np


class DevicePointer:
    """`T*` parameter: a CuPy array on the GPU, passed as its device address.

    Checks the dtype matches T, so passing a float64 array to a `float*`
    kernel fails here instead of producing garbage on the GPU.
    """

    def __init__(self, dtype: type[np.generic] | None) -> None:
        self.dtype = None if dtype is None else np.dtype(dtype)

    def __call__(self, value: Any) -> int:
        if not isinstance(value, cp.ndarray):
            raise TypeError(f"expected a cupy.ndarray, got {type(value).__name__}")
        if self.dtype is not None and value.dtype != self.dtype:
            raise TypeError(f"expected a {self.dtype} array, got {value.dtype}")
        if not value.flags.c_contiguous:
            raise ValueError("expected a C-contiguous array, use cp.ascontiguousarray()")
        return value.data.ptr

    def __repr__(self) -> str:
        return f"DevicePointer({self.dtype})"


# Scalars: plain Python numbers, converted to the exact C++ width.
bool_ = Annotated[bool, np.bool_]
int8 = Annotated[int, np.int8]
uint8 = Annotated[int, np.uint8]
int16 = Annotated[int, np.int16]
uint16 = Annotated[int, np.uint16]
int32 = Annotated[int, np.int32]
uint32 = Annotated[int, np.uint32]
int64 = Annotated[int, np.int64]
uint64 = Annotated[int, np.uint64]
size_t = Annotated[int, np.uint64]
float32 = Annotated[float, np.float32]
float64 = Annotated[float, np.float64]

# Pointers: CuPy arrays of the matching dtype.
BoolArray = Annotated[cp.ndarray, DevicePointer(np.bool_)]
Int8Array = Annotated[cp.ndarray, DevicePointer(np.int8)]
UInt8Array = Annotated[cp.ndarray, DevicePointer(np.uint8)]
Int16Array = Annotated[cp.ndarray, DevicePointer(np.int16)]
UInt16Array = Annotated[cp.ndarray, DevicePointer(np.uint16)]
Int32Array = Annotated[cp.ndarray, DevicePointer(np.int32)]
UInt32Array = Annotated[cp.ndarray, DevicePointer(np.uint32)]
Int64Array = Annotated[cp.ndarray, DevicePointer(np.int64)]
UInt64Array = Annotated[cp.ndarray, DevicePointer(np.uint64)]
Float32Array = Annotated[cp.ndarray, DevicePointer(np.float32)]
Float64Array = Annotated[cp.ndarray, DevicePointer(np.float64)]
RawArray = Annotated[cp.ndarray, DevicePointer(None)]  # void*: any dtype

# C++ scalar type -> (scalar name, pointer name) in this module.
C_TYPES: dict[str, tuple[str, str]] = {
    "bool": ("bool_", "BoolArray"),
    "char": ("int8", "Int8Array"),
    "signed char": ("int8", "Int8Array"),
    "int8_t": ("int8", "Int8Array"),
    "unsigned char": ("uint8", "UInt8Array"),
    "uint8_t": ("uint8", "UInt8Array"),
    "short": ("int16", "Int16Array"),
    "int16_t": ("int16", "Int16Array"),
    "unsigned short": ("uint16", "UInt16Array"),
    "uint16_t": ("uint16", "UInt16Array"),
    "int": ("int32", "Int32Array"),
    "int32_t": ("int32", "Int32Array"),
    "unsigned": ("uint32", "UInt32Array"),
    "unsigned int": ("uint32", "UInt32Array"),
    "uint32_t": ("uint32", "UInt32Array"),
    "long long": ("int64", "Int64Array"),
    "int64_t": ("int64", "Int64Array"),
    "unsigned long long": ("uint64", "UInt64Array"),
    "uint64_t": ("uint64", "UInt64Array"),
    "size_t": ("size_t", "UInt64Array"),
    "float": ("float32", "Float32Array"),
    "double": ("float64", "Float64Array"),
    "void": ("", "RawArray"),
}
