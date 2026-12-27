import os
from pathlib import Path
import subprocess
import sys

def test_suite_collection_does_not_require_optional_pytorch():
    code = """
import importlib.abc
import sys
class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("torch is not installed", name="torch")
sys.meta_path.insert(0, NoTorch())
import pytest
raise SystemExit(pytest.main(["-p", "no:cacheprovider", "--collect-only", "-q", "tests"]))
"""
    env=os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"]="1"
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"]="1"
    result=subprocess.run([sys.executable,"-B","-c",code],
        cwd=Path(__file__).resolve().parents[2],env=env,text=True,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=90)
    assert result.returncode == 0, result.stdout
