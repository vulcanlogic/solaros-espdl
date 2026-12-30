"""Paths to the provider and corresponding firmware SDK."""
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("SOLAROS_FIRMWARE_PROJECT_DIR", REPO.parent / "solar_os")).resolve()
sys.path.insert(0, str(REPO / "scripts"))
