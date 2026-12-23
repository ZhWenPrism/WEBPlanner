import pytest
from webplanner.cli.main import build_parser

@pytest.mark.parametrize("argv,name,values", [
    (["synth","--out","data"],"cmd_synth",{"n":60,"size":80}),
    (["train-seg","--fold","1","--resume"],"cmd_train_seg",{"fold":1,"resume":True}),
    (["predict-seg","--checkpoints","models","--out","pred"],"cmd_predict_seg",{"cases":"external"}),
    (["plan","--model","locked"],"cmd_plan",{"case_id":"case","out":"report"}),
    (["demo"],"cmd_demo",{"n":36,"segmentation":False}),
])
def test_existing_cli_commands_keep_options_defaults_and_dispatch_names(argv,name,values):
    args=build_parser().parse_args(argv)
    assert args.func.__name__ == name
    for key,value in values.items():
        assert getattr(args,key) == value

def test_missing_required_options_still_fail_before_dispatch():
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(["plan"])
    assert error.value.code == 2


def test_selected_command_dispatches_to_the_existing_synthetic_pipeline(tmp_path, monkeypatch):
    from webplanner.cli.main import main
    import csv
    import inspect
    from webplanner.cli.main import cmd_synth
    monkeypatch.setattr(inspect.getmodule(cmd_synth), "write_environment", lambda directory: None)
    destination=tmp_path/"cohort"
    assert main(["synth","--out",str(destination),"--n","1","--size","16","--seed","4"]) == 0
    with (destination/"cohort.csv").open(encoding="utf-8",newline="") as source:
        rows=list(csv.DictReader(source))
    assert len(rows) == 1
    assert (destination/"images"/(rows[0]["case_id"]+".npz")).is_file()
    assert (destination/"labels"/(rows[0]["case_id"]+".npz")).is_file()
