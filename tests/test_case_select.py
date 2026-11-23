"""Tests for general/case_select.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from general.case_select import (  # noqa: E402
    case_tag,
    expand_patterns,
    find_cases,
    patterns_label,
)


@pytest.fixture
def root(tmp_path):
    for name in ["run1a-base", "run1b-hires", "run2a-from_run1a", "notes"]:
        (tmp_path / name).mkdir()
    (tmp_path / "run1a-base" / "BOUT.dmp.0.nc").touch()
    (tmp_path / "run1c.txt").touch()  # a file, not a case folder
    return tmp_path


def names(cases):
    return [c.name for c in cases]


def test_prefix_gets_a_wildcard():
    assert expand_patterns(["run1", "run2*", "run?a", "run[12]"]) == [
        "run1*", "run2*", "run?a", "run[12]"]


def test_patterns_match_folders_once(root):
    cases = find_cases(["run1", "run1a*", "*from_run1a"], root=root)
    assert names(cases) == ["run1a-base", "run1b-hires", "run2a-from_run1a"]


def test_require_filters_cases(root):
    assert names(find_cases(["run"], root=root, require="BOUT.dmp.0.nc")) == ["run1a-base"]


def test_no_match_exits(root):
    with pytest.raises(SystemExit, match="run9"):
        find_cases(["run9"], root=root)


def test_tag_and_label(root):
    assert case_tag(root / "run2a-from_run1a") == "run2a"
    assert patterns_label(["cases/run1", "run2*"]) == "run1*_run2*"
