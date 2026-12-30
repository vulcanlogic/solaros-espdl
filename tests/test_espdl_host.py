"""Compile and execute the provider's schema and worker regression suites."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from espdl_test_paths import ROOT, REPO


class EspdlHostTest(unittest.TestCase):
    def test_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "schema"
            subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                            "-idirafter", str(ROOT / "include"), "-I" + str(ROOT / "tests/host"),
                            "-I" + str(ROOT / "src/services"), "-I" + str(REPO / "schema/include"),
                            str(REPO / "tests/host/inference_schema_test.cpp"),
                            str(REPO / "schema/solar_os_espdl_validate.cpp"), "-o", str(binary)], check=True)
            subprocess.run([str(binary)], cwd=ROOT / "tests/host", check=True)

    def test_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            for cores in (1, 2):
                with self.subTest(cores=cores):
                    binary = Path(directory) / f"workers-{cores}"
                    subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                                    f"-DCONFIG_FREERTOS_NUMBER_OF_CORES={cores}",
                                    str(REPO / "tests/host/espdl_workers_test.cpp"), "-o", str(binary)], check=True)
                    subprocess.run([str(binary)], check=True)
