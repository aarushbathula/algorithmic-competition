import subprocess

from src.run import REPO, git_state, meta_path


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
