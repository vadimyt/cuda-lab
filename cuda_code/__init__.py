"""Typed Python bindings for NVRTC-compiled .cu kernels.

Workflow:

1. Write or change kernels/foo.cu.
2. Run `python -m cuda_code generate`: it writes kernels/foo.py, a class
   with one typed method per kernel.
3. Use it:

       foo = Foo(device)
       foo.my_kernel(Launch.for_size(stream, n), a, b, n)

If foo.cu's kernel signatures change and foo.py isn't regenerated, Foo(device)
raises StaleBindingsError instead of launching with the wrong arguments.
"""

import functools
import inspect
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Callable, ClassVar, TypeVar, get_args, get_origin, get_type_hints

import cuda.core as cu

from cuda_code.cu_parser import parse_file, signature_hash

__all__ = ["CudaModule", "Launch", "StaleBindingsError", "compile_kernels", "kernel"]


class StaleBindingsError(Exception):
    pass


@dataclass
class Launch:
    """Where and how wide to run a kernel: stream + grid of blocks of threads."""
    stream: cu.Stream
    grid: int | tuple[int, ...]
    block: int | tuple[int, ...]

    @classmethod
    def for_size(cls, stream: cu.Stream, n: int, block: int = 256) -> "Launch":
        """Enough blocks of `block` threads to give every one of `n` elements a thread."""
        return cls(stream, grid=(n + block - 1) // block, block=block)

    @property
    def config(self) -> cu.LaunchConfig:
        return cu.LaunchConfig(grid=self.grid, block=self.block)


F = TypeVar("F", bound=Callable[..., None])


def kernel(name_expression: str) -> Callable[[F], F]:
    """Mark a method as the launcher for `name_expression` in the class's .cu file.

    The method body is never run: its signature is only there for the editor.
    The returned method converts each argument by its annotation (see
    cuda_code.params) and launches the compiled kernel.
    """
    def decorate(stub: F) -> F:
        hints = get_type_hints(stub, include_extras=True)
        params = list(inspect.signature(stub).parameters)[2:]  # skip self, launch
        converters = [_converter(hints[p]) for p in params]

        @functools.wraps(stub)
        def launch_kernel(self: "CudaModule", launch: Launch, *args: Any) -> None:
            if len(args) != len(params):
                raise TypeError(f"{stub.__name__}() takes {len(params)} kernel arguments "
                                f"({', '.join(params)}), got {len(args)}")
            kernel_args = []
            for name, convert, arg in zip(params, converters, args):
                try:
                    kernel_args.append(convert(arg))
                except (TypeError, ValueError, OverflowError) as e:
                    raise type(e)(f"{stub.__name__}() argument {name}: {e}") from None
            cu.launch(launch.stream, launch.config, self.kernels[name_expression], *kernel_args)

        launch_kernel.name_expression = name_expression  # type: ignore[attr-defined]
        return launch_kernel  # type: ignore[return-value]
    return decorate


def _converter(hint: Any) -> Callable[[Any], Any]:
    if get_origin(hint) is Annotated:
        return get_args(hint)[1]
    return lambda value: value


class CudaModule:
    """Base class: compiles `source` once and binds every @kernel method to it."""
    source: ClassVar[str]                    # .cu file, relative to the subclass's .py file
    signature_hash: ClassVar[str | None] = None  # set by codegen; None skips the check

    def __init__(self, device: cu.Device, debug: bool = False) -> None:
        path = self.source_path()
        self._check_up_to_date(path)
        names = [m.name_expression for _, m in inspect.getmembers(type(self))
                 if hasattr(m, "name_expression")]
        code = compile_kernels(device, path, tuple(names), debug=debug)
        self.kernels: dict[str, cu.Kernel] = {name: code.get_kernel(name) for name in names}

    @classmethod
    def source_path(cls) -> Path:
        """`source` resolved next to the class that declares it.

        That's the generated binding, even when called on a hand-written
        subclass that lives elsewhere.
        """
        return cls._declaring_file().parent / cls.source

    @classmethod
    def _declaring_file(cls) -> Path:
        owner = next(c for c in cls.__mro__ if "source" in vars(c))
        module_file = sys.modules[owner.__module__].__file__
        assert module_file is not None
        return Path(module_file)

    @classmethod
    def _check_up_to_date(cls, path: Path) -> None:
        if cls.signature_hash is None:
            return
        if signature_hash(parse_file(path)) != cls.signature_hash:
            raise StaleBindingsError(
                f"{path.name} changed since {cls._declaring_file().name} "
                f"was generated. Run: python -m cuda_code generate")


def compile_kernels(dev: cu.Device, path: Path, name_expressions: tuple[str, ...],
                    debug: bool = False) -> cu.ObjectCode:
    """Compile a .cu file with NVRTC for `dev`.

    The file path is the NVRTC program name, so compile errors read
    `kernels/vector_add.cu(13): error: ...`. With debug=True the cubin carries
    line info, which compute-sanitizer and Nsight Compute map back to the .cu.
    """
    options = cu.ProgramOptions(
        name=str(path.relative_to(Path.cwd())) if path.is_relative_to(Path.cwd()) else str(path),
        std="c++17",
        arch=f"sm_{dev.arch}",
        lineinfo=debug,
    )
    prog = cu.Program(path.read_text(encoding="utf-8"), code_type="c++", options=options)
    return prog.compile("cubin", name_expressions=name_expressions)
