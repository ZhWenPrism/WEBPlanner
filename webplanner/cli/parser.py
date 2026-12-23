"""Argument parsing and deferred command dispatch."""
from __future__ import annotations
import argparse
from .. import __version__

def _command(name):
    def run(args):
        from . import commands
        return getattr(commands, name)(args)
    run.__name__ = name
    return run

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="webplanner", description="AI planning of WEB device size from 3D rotational angiography")
    p.add_argument("--version", action="version", version=f"webplanner {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, help_, config=True):
        s = sub.add_parser(name, help=help_, description=help_)
        if config:
            s.add_argument("--config", default="configs/experiment/development.yaml")
            s.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="configuration overrides")
        s.set_defaults(func=_command(fn))
        return s

    s = add("synth", "cmd_synth", "generate a synthetic cohort of phantoms", config=False)
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=60)
    s.add_argument("--size", type=int, default=80, help="phantom grid size (voxels per side)")
    s.add_argument("--seed", type=int, default=0)

    add("split", "cmd_split", "external centre, patient-level folds and leave-one-centre-out folds")
    s = add("export-nnunet", "cmd_export_nnunet", "write the development cohort in nnU-Net v2 raw format with our folds")
    s.add_argument("--out", required=True)
    s = add("train-seg", "cmd_train_seg", "train the anatomy network on one fold (native backend)")
    s.add_argument("--fold", type=int, default=0)
    s.add_argument("--resume", action="store_true")
    s = add("predict-seg", "cmd_predict_seg", "segment cases with the fold ensemble")
    s.add_argument("--checkpoints", required=True)
    s.add_argument("--cases", choices=["external", "development", "all"], default="external")
    s.add_argument("--out", required=True)
    s.add_argument("--nifti", action="store_true")
    s = add("analyze", "cmd_analyze", "neck frame, morphometry and planning factors for every case")
    s.add_argument("--labels", default=None, help="label directory (default: label paths in the cohort file)")
    s.add_argument("--out", required=True)
    s = add("fit-elongation", "cmd_fit_elongation", "fit the elongation coefficient k on post-deployment VasoCT", config=False)
    s.add_argument("--vasoct", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=0)
    s = add("deploy", "cmd_deploy", "virtual deployment of every catalogue size")
    s.add_argument("--labels", default=None)
    s.add_argument("--elongation", default=None)
    s.add_argument("--out", required=True)
    s = add("train-ranker", "cmd_train_ranker", "develop and lock the size-ranking model (or --loco)")
    s.add_argument("--labels", default=None)
    s.add_argument("--elongation", default=None)
    s.add_argument("--loco", action="store_true")
    s = add("plan", "cmd_plan", "plan one case with a locked model", config=False)
    s.add_argument("--model", required=True)
    s.add_argument("--image", default=None)
    s.add_argument("--labels", default=None)
    s.add_argument("--checkpoints", default=None, help="segmentation checkpoints (used when --labels is absent)")
    s.add_argument("--case-id", default="case")
    s.add_argument("--location", default="other")
    s.add_argument("--ruptured", choices=["yes", "no"], default=None)
    s.add_argument("--tortuosity", choices=["minimal", "moderate", "severe"], default=None)
    s.add_argument("--out", default="report")
    s = add("evaluate", "cmd_evaluate", "external validation of a locked model")
    s.add_argument("--model", required=True)
    s.add_argument("--labels", default=None)
    s.add_argument("--out", default=None)
    s = add("reader-study", "cmd_reader_study", "analysis of the clinical evaluation reads", config=False)
    s.add_argument("--reads", required=True)
    s.add_argument("--cases", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n-boot", type=int, default=4000)
    s.add_argument("--seed", type=int, default=0)
    s = add("demo", "cmd_demo", "synthetic end-to-end run", config=False)
    s.add_argument("--out", default="outputs/demo")
    s.add_argument("--n", type=int, default=36)
    s.add_argument("--size", type=int, default=80)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--segmentation", action="store_true", help="also run a short segmentation training (needs PyTorch)")
    s.add_argument("--clean", action="store_true")
    return p

