import json
import subprocess

import pytest

from src.run import REPO, check_same_design, git_state, meta_path


def test_meta_path_never_overwrites(tmp_path):
    assert meta_path(tmp_path).name == "meta.json"
    (tmp_path / "meta.json").write_text("{}")
    assert meta_path(tmp_path).name == "meta.1.json"
    (tmp_path / "meta.1.json").write_text("{}")
    assert meta_path(tmp_path).name == "meta.2.json"


def test_git_state_reads_this_repo_from_any_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    commit, dirty = git_state()
    assert commit == head
    assert isinstance(dirty, bool)


def config(communication):
    return {"firms": [{"communication": communication, "model": "x"}] * 2,
            "market": {"c": 1.0}, "punishment": {"deviator": 0},
            "backend": {"models": {"x": "m", "y": None}, "temperature": 1.0, "gpu_usd_per_hour": None}}


def test_resume_refuses_a_different_design(tmp_path):
    check_same_design(tmp_path, config("none"))
    (tmp_path / "meta.json").write_text(json.dumps({"config": config("none")}))
    harmless = config("none")
    harmless["backend"]["gpu_usd_per_hour"] = 2.0
    harmless["backend"]["models"]["y"] = "unused"
    check_same_design(tmp_path, harmless)
    other_deviator = {**config("none"), "punishment": {"deviator": 1}}
    with pytest.raises(SystemExit, match="punishment"):
        check_same_design(tmp_path, other_deviator)
    other_model = config("none")
    other_model["backend"]["models"]["x"] = "other"
    with pytest.raises(SystemExit, match="models"):
        check_same_design(tmp_path, other_model)
    with pytest.raises(SystemExit, match="firms"):
        check_same_design(tmp_path, config("full"))
