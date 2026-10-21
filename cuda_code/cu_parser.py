"""Find the `__global__` kernels in a .cu file and their parameters.

A small regex parser, not a C++ compiler: it understands what kernels launched
from Python normally look like:

    // Adds two vectors.            <- becomes the Python docstring
    // @instantiate float           <- one line per template instantiation
    // @instantiate double
    template<typename T>
    __global__ void vector_add(const T* A, const T* B, T* C, size_t N) { ... }

Parameters must be scalars or pointers to the types in params.C_TYPES.
"""

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from cuda_code.params import C_TYPES


class KernelParseError(Exception):
    pass


@dataclass
class Param:
    name: str
    ctype: str          # as written, template arguments filled in, e.g. "const float*"
    base: str           # resolved scalar type, e.g. "float"
    pointer: bool


@dataclass
class Instantiation:
    name_expression: str    # what NVRTC looks up, e.g. "vector_add<float>"
    method: str             # Python method name, e.g. "vector_add"
    params: list[Param]


@dataclass
class Kernel:
    name: str
    doc: str
    instantiations: list[Instantiation]
    line: int = field(compare=False)


KERNEL_RE = re.compile(
    r"(?P<doc>(?:^[ \t]*//[^\n]*\n)*)"
    r"[ \t]*(?:template\s*<(?P<tparams>[^>]*)>\s*)?"
    r"(?:extern\s+\"C\"\s+)?"
    r"__global__\s+void\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?"
    r"(?P<name>\w+)\s*\((?P<params>[^)]*)\)",
    re.M,
)
QUALIFIERS_RE = re.compile(r"\b(const|volatile|__restrict__|__restrict|restrict)\b")


def parse_kernels(source: str, filename: str = "<source>") -> list[Kernel]:
    source = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group().count("\n"), source, flags=re.S)
    return [_parse_kernel(m, source, filename) for m in KERNEL_RE.finditer(source)]


def parse_file(path: Path) -> list[Kernel]:
    return parse_kernels(path.read_text(encoding="utf-8"), str(path))


def signature_hash(kernels: list[Kernel]) -> str:
    """Fingerprint of everything the generated bindings depend on.

    Editing a kernel body doesn't change it; renaming a kernel or changing
    its parameters, instantiations or doc comment does.
    """
    data = [{k: v for k, v in asdict(kernel).items() if k != "line"} for kernel in kernels]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def _parse_kernel(m: re.Match[str], source: str, filename: str) -> Kernel:
    name = m["name"]
    line = source.count("\n", 0, m.start("name")) + 1
    where = f"{filename}:{line}: kernel {name}"

    doc_lines, instantiate = [], []
    for raw in m["doc"].splitlines():
        text = raw.strip()[2:].strip()
        if text.startswith("@instantiate"):
            instantiate.append(text.removeprefix("@instantiate").strip())
        else:
            doc_lines.append(text)
    doc = "\n".join(doc_lines).strip()

    type_params = [_template_param_name(p) for p in _split_top_level(m["tparams"] or "")]
    if type_params and not instantiate:
        raise KernelParseError(f"{where} is a template; add a line like "
                               f"`// @instantiate {', '.join('float' for _ in type_params)}` above it")
    if instantiate and not type_params:
        raise KernelParseError(f"{where} has @instantiate but is not a template")

    params_text = re.sub(r"//[^\n]*", "", m["params"])
    raw_params = [p for p in _split_top_level(params_text) if p and p != "void"]

    instantiations = []
    for args_text in instantiate or [""]:
        args = _split_top_level(args_text) if args_text else []
        if len(args) != len(type_params):
            raise KernelParseError(f"{where}: `@instantiate {args_text}` gives {len(args)} template "
                                   f"arguments, the template has {len(type_params)}")
        substitutions = {tp: arg for tp, arg in zip(type_params, args) if tp}
        expression = f"{name}<{', '.join(args)}>" if args else name
        method = name
        if len(instantiate) > 1:
            method += "_" + "_".join(re.sub(r"\W+", "_", a).strip("_") for a in args)
        params = [_parse_param(p, substitutions, where) for p in raw_params]
        instantiations.append(Instantiation(expression, method, params))
    return Kernel(name, doc, instantiations, line)


def _parse_param(text: str, substitutions: dict[str, str], where: str) -> Param:
    m = re.fullmatch(r"(?P<type>.*?)(?P<name>\w+)\s*(?P<array>\[\s*\])?", text.strip(), re.S)
    if not m or not m["type"].strip():
        raise KernelParseError(f"{where}: can't read parameter `{text.strip()}`")
    ctype = re.sub(r"\w+", lambda w: substitutions.get(w[0], w[0]), " ".join(m["type"].split()))
    pointer = ctype.count("*") + bool(m["array"])
    base = " ".join(QUALIFIERS_RE.sub(" ", ctype).replace("*", " ").split())
    if pointer > 1:
        raise KernelParseError(f"{where}: parameter `{text.strip()}`: pointer-to-pointer is not supported")
    if base not in C_TYPES or (base == "void" and not pointer):
        supported = ", ".join(t for t in C_TYPES if t != "void")
        raise KernelParseError(f"{where}: parameter `{text.strip()}` has type `{base}`; supported: "
                               f"{supported} (and pointers to them, or void*)")
    return Param(m["name"], ctype + ("*" if m["array"] else ""), base, bool(pointer))


def _template_param_name(text: str) -> str:
    """Name of a type parameter (`typename T` -> "T"); "" for non-type ones (`int N`)."""
    m = re.fullmatch(r"(?:typename|class)\s+(\w+)(?:\s*=.*)?", text.strip(), re.S)
    return m[1] if m else ""


def _split_top_level(text: str) -> list[str]:
    parts, depth, current = [], 0, ""
    for ch in text:
        depth += {"<": 1, "(": 1, ">": -1, ")": -1}.get(ch, 0)
        if ch == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += ch
    if current.strip():
        parts.append(current.strip())
    return parts
