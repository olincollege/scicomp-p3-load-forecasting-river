"""
Non-comprehensive test that most steps run smoothly, without errors.
"""

import sys
import matplotlib.pyplot as plt
import main
import pytest
import os

@pytest.mark.parametrize(
    ("step", "raw_inputs"),
    [
        pytest.param("1", ["n"]), # no inputs
        pytest.param("2", ["n"]), # no inputs
        pytest.param("3", ["n"]), # no inputs
        pytest.param("10", ["1", "10", "__TMP_MODEL_PATH__", "n"]), # select first model, train for 10 epochs, save to a temporary path, then exit
        pytest.param("11", ["1", "", "n"]), # select first model, use default path, then exit
        pytest.param("20", ["n"]), # no inputs
        pytest.param("21", ["1", "", "", "n"]), # select first model, use default path, interpret on all samples, then exit 
        # steps 0 and 12 intentionally skipped (requires ISO-NE downloads that are impractical to automate for testing)
    ],
    ids=lambda val: f"{'step-' + val if isinstance(val, str) else ''}"
)
def test_steps_run_smoothly(monkeypatch, tmp_path, step, raw_inputs):
    # confirm that data has been downloaded before running any steps
    try:
        data_files = [f for f in os.listdir("data/raw") if f.startswith("rt_hourlysysload_")]
        assert data_files, "No data files found in data/raw. Please unzip data/raw.zip so that all the rt_hourlysysload* files are in data/raw/ or run step 0 to scrape the data."
    except FileNotFoundError:
        pytest.fail("data/raw directory not found. Please unzip data/raw.zip so that all the rt_hourlysysload* files are in data/raw/ or run step 0 to scrape the data.")
    resolved_inputs = [
        str(tmp_path / "test_model.pth") if value == "__TMP_MODEL_PATH__" else value
        for value in raw_inputs
    ]
    inputs = [step, *resolved_inputs]

    monkeypatch.setattr("builtins.input", lambda _: inputs.pop(0)) # mock input to return the next value from the inputs list each time it's called
    monkeypatch.setattr("sys.argv", [sys.argv[0]]) # rest sys.argv to prevent main from thinking there's a cli arg
    monkeypatch.setattr("sys.exit", lambda *_args, **_kwargs: None) # prevent sys.exit from actually exiting the test runner
    monkeypatch.setattr(plt, "show", lambda *_args, **_kwargs: None)  # prevent plots from blocking tests
    main.main()
