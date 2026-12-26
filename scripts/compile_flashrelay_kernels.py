"""Compiles FlashRelay's kernels.cu to the kernels.ptx beside it, or with --check says
whether the committed file is what kernels.cu compiles to (exit code 1 if not).

    python scripts/compile_flashrelay_kernels.py [--check] NVCC

NVCC is the compiler kernels.ptx.txt names; on Windows it needs MSVC's cl.exe on PATH."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

KERNELS = (
    Path(__file__).resolve().parents[1]
    / "libs/spandrel/spandrel/architectures/FlashRelayFamilies/__arch/cuda"
)
OPTIONS = ["-ptx", "-arch=sm_80", "-O3", "--use_fast_math", "-std=c++17"]
# The compiler writes its own, newer .version; no instruction here needs it, and older
# drivers refuse it.
PTX_VERSION = "8.0"


def compiled(nvcc: str) -> str:
    with tempfile.TemporaryDirectory() as folder:
        for name in ("kernels.cu", "common.cuh"):
            shutil.copy(KERNELS / name, folder)
        command = [nvcc, *OPTIONS, "-o", "kernels.ptx", "kernels.cu"]
        subprocess.run(command, cwd=folder, check=True)
        ptx = Path(folder, "kernels.ptx").read_text()
    return re.sub(r"(?m)^\.version .*$", f".version {PTX_VERSION}", ptx, count=1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("nvcc")
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    ptx, committed = compiled(arguments.nvcc), KERNELS / "kernels.ptx"
    if not arguments.check:
        committed.write_text(ptx, newline="\n")
        return 0
    same = committed.read_text() == ptx
    print("identical" if same else "different", f"({len(ptx.splitlines())} lines)")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
