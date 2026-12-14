"""Compile the C++ CFAR kernels into a shared library next to this file.

    python -m sarship.cfar.build_native
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "native", "cfar.cpp")


def lib_path() -> str:
    name = "cfar_native.dll" if sys.platform == "win32" else "libcfar_native.so"
    return os.path.join(HERE, "native", name)


def build(compiler: str | None = None, openmp: bool = True) -> str:
    cxx = compiler or os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        raise RuntimeError("No C++ compiler found (install g++ / MinGW-w64 or clang).")
    cmd = [cxx, "-O3", "-std=c++17", "-shared", SRC, "-o", lib_path()]
    if sys.platform == "win32":
        cmd += ["-static", "-static-libgcc", "-static-libstdc++"]
    else:
        cmd += ["-fPIC"]
    if openmp:
        cmd += ["-fopenmp"]
    print(" ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 and openmp:
        print("OpenMP build failed, retrying single-threaded:\n", res.stderr)
        return build(cxx, openmp=False)
    if res.returncode != 0:
        raise RuntimeError(res.stderr)
    return lib_path()


if __name__ == "__main__":
    print("built:", build())
