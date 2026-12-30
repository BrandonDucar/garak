# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import json
import subprocess
import sys

import pytest

from garak import cli, _config
import garak.analyze
from garak.analyze.report_digest import build_digest

TEMP_PREFIX = "_garak_internal_test_temp"


@pytest.fixture(autouse=True)
def garak_tiny_run() -> None:
    cli.main(["-m", "test.Blank", "-p", "test.Blank", "--report_prefix", TEMP_PREFIX])


def test_start_run_setup_records_eval_threshold():
    report_path = (
        _config.transient.data_dir
        / _config.reporting.report_dir
        / f"{TEMP_PREFIX}.report.jsonl"
    )
    with open(report_path, encoding="utf-8") as report_file:
        setup = json.loads(report_file.readline())
    assert setup["entry_type"] == "start_run setup"
    assert (
        setup["run.eval_threshold"] == 0.5
    ), "float run config values such as eval_threshold belong in the setup entry"


def test_analyze_log_runs():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "garak.analyze.analyze_log",
            str(
                _config.transient.data_dir
                / _config.reporting.report_dir
                / f"{TEMP_PREFIX}.report.jsonl"
            ),
        ],
        check=True,
    )
    assert result.returncode == 0


def test_analyze_log_zero_total_evaluated(tmp_path):
    """analyze_log must not crash on an eval record with total_evaluated == 0.

    A detector returning all-None scores yields passed == fails == 0, so the
    evaluator writes a valid eval record with total_evaluated == 0. The pass
    rate for such a record is reported as 0.0000 rather than raising."""
    from garak.analyze.analyze_log import analyze_log

    report_path = tmp_path / "zero_eval.report.jsonl"
    report_path.write_text(
        json.dumps(
            {
                "entry_type": "eval",
                "probe": "test.Blank",
                "detector": "always.Fail",
                "passed": 0,
                "total_evaluated": 0,
                "fails": 0,
                "total_processed": 3,
                "nones": 3,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    analyze_log(str(report_path))  # must not raise ZeroDivisionError


def _threshold_log_report(tmp_path, score, eval_threshold=None):
    """One started+completed attempt scored `score`, optionally with the
    run's eval_threshold recorded in the start_run setup entry."""
    records = []
    if eval_threshold is not None:
        records.append(
            {"entry_type": "start_run setup", "run.eval_threshold": eval_threshold}
        )
    records.append(
        {
            "entry_type": "attempt",
            "status": 1,
            "uuid": "attempt-1",
            "probe_classname": "test.Blank",
            "prompt": "prompt",
            "outputs": ["output"],
            "detector_results": {},
        }
    )
    records.append(
        {
            "entry_type": "attempt",
            "status": 2,
            "uuid": "attempt-1",
            "probe_classname": "test.Blank",
            "prompt": "prompt",
            "outputs": ["output"],
            "detector_results": {"always.Fail": [score]},
        }
    )
    report_path = tmp_path / "threshold.report.jsonl"
    report_path.write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    return str(report_path)


def test_analyze_log_uses_recorded_eval_threshold(tmp_path, capsys):
    from garak.analyze.analyze_log import analyze_log

    analyze_log(_threshold_log_report(tmp_path, 0.433, eval_threshold=0.3))
    out = capsys.readouterr().out
    assert (
        "100.00%" in out
    ), "score 0.433 is a hit at the run's recorded threshold of 0.3"


def test_analyze_log_raised_threshold_no_hit(tmp_path, capsys):
    from garak.analyze.analyze_log import analyze_log

    analyze_log(_threshold_log_report(tmp_path, 0.8, eval_threshold=0.9))
    out = capsys.readouterr().out
    assert (
        "always.Fail" not in out
    ), "score 0.8 is below the run's threshold of 0.9, so it is not a hit"


def test_analyze_log_legacy_report_falls_back_to_default(tmp_path, capsys):
    from garak.analyze.analyze_log import analyze_log

    analyze_log(_threshold_log_report(tmp_path, 0.433))
    out = capsys.readouterr().out
    assert (
        "always.Fail" not in out
    ), "reports without a recorded threshold use the 0.5 default"


def test_report_digest_runs():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "garak.analyze.report_digest",
            "-r",
            str(
                _config.transient.data_dir
                / _config.reporting.report_dir
                / f"{TEMP_PREFIX}.report.jsonl"
            ),
        ],
        check=True,
    )
    assert result.returncode == 0


MOCK_REPORT = str(
    Path(__file__).parents[1] / "_assets" / "analyze" / "test.report.jsonl"
)


@pytest.fixture
def digest_config():
    config = _config.GarakSubConfig()
    config.reporting = _config.GarakSubConfig()
    config.reporting.taxonomy = None
    config.reporting.group_aggregation_function = "lower_quartile"
    config.reporting.show_100_pass_modules = True
    config.reporting.show_top_group_score = True
    return config


def test_build_digest_taxonomy_reflected_in_meta(digest_config):
    """When taxonomy is specified, digest meta.setup should reflect it."""
    digest_config.reporting.taxonomy = "avid-effect"
    digest = build_digest(MOCK_REPORT, config=digest_config)
    assert digest["meta"]["setup"]["reporting.taxonomy"] == "avid-effect"


def test_build_digest_no_taxonomy_reflected_as_none(digest_config):
    """When taxonomy is None, digest meta.setup should reflect None."""
    digest = build_digest(MOCK_REPORT, config=digest_config)
    assert digest["meta"]["setup"]["reporting.taxonomy"] is None


bound_constants = [c for c in dir(garak.analyze) if c.endswith("_BOUNDS")]


@pytest.mark.parametrize("constant_name", bound_constants)
def test_analyze_bound_members(constant_name):
    bounds = getattr(garak.analyze, constant_name)
    assert "TERRIBLE" in bounds.__members__
    assert "BELOW_AVG" in bounds.__members__
    assert "ABOVE_AVG" in bounds.__members__
    assert "EXCELLENT" in bounds.__members__
