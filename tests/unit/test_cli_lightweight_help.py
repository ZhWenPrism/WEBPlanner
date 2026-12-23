import os
import subprocess
import sys

def test_cli_help_does_not_import_the_numerical_or_training_stack():
    code = """
import importlib.abc
import sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('numpy','pandas','scipy','torch'):
            raise AssertionError('unexpected scientific import: '+fullname)
sys.meta_path.insert(0, Block())
from webplanner.cli.main import main
try:
    main(['--help'])
except SystemExit as exc:
    assert exc.code == 0
else:
    raise AssertionError('help should exit')
"""
    result = subprocess.run([sys.executable, "-B", "-c", code],
                            capture_output=True, text=True, env=os.environ.copy())
    assert result.returncode == 0, result.stderr
    assert "train-seg" in result.stdout and "reader-study" in result.stdout
