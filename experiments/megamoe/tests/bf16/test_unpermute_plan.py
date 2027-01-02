# Copyright (c) 2026, FlexBal contributors
from pathlib import Path
import shutil
import subprocess

import pytest


def test_unpermute_plan():
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler is required")
    root = Path(__file__).resolve().parents[4]
    src = Path(__file__).with_name("unpermute_plan_test.cpp")
    flags = ["-std=c++17", "-fsyntax-only", "-Wall", "-Wextra", "-Werror", f"-iquote{root}"]
    subprocess.run([compiler, *flags, str(src)], check=True, timeout=60)
