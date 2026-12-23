"""Command-line entry point."""
from __future__ import annotations
import sys
from typing import Optional, Sequence
from .parser import build_parser

_LEGACY = ('_catalogue', '_cfg', '_deployer', '_develop', '_manifest', '_outdir', '_plan_cases', '_records', '_thresholds', 'cmd_analyze', 'cmd_demo', 'cmd_deploy', 'cmd_evaluate', 'cmd_export_nnunet', 'cmd_fit_elongation', 'cmd_plan', 'cmd_predict_seg', 'cmd_reader_study', 'cmd_split', 'cmd_synth', 'cmd_train_ranker', 'cmd_train_seg', 'log')

def __getattr__(name):
    if name in _LEGACY:
        from . import commands
        return getattr(commands, name)
    raise AttributeError(name)

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0

if __name__ == "__main__":
    sys.exit(main())
