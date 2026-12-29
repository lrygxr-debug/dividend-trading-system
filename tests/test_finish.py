"""用本地临时仓库检验交付流程，不访问 GitHub。"""
import os
import subprocess

import pytest

from scripts import finish


def test_runtime_paths():
    assert finish.runtime({"engine/backtest.py"})
    assert finish.runtime({"dashboard_template.html"})
    assert not finish.runtime({"README.md", "tests/test_finish.py"})


def test_delivery(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    remote = tmp_path / "origin.git"
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(finish, "ROOT", work)
    monkeypatch.setattr(finish, "ORIGIN", str(remote))
    monkeypatch.setattr(finish.sys, "argv", ["finish", "验证自动上传"])
    git = finish.git
    git("init", "--bare", "-b", "main", str(remote))
    git("init", "-b", "main")
    git("config", "core.autocrlf", "input")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    git("config", "commit.gpgsign", "false")
    git("config", "core.hooksPath", str(tmp_path / "empty-hooks"))
    git("remote", "add", "origin", str(remote))
    (work / "CHANGELOG.md").write_text("## 未发布\n", encoding="utf-8")
    git("add", "CHANGELOG.md")
    git("commit", "-m", "base")
    git("push", "origin", "main")
    base = git("rev-parse", "HEAD")
    (work / "pipeline.py").write_text("# demo\n", encoding="utf-8")
    git("add", "pipeline.py")
    real_check = finish.check
    failure = "network"

    def simulate(*args):
        if failure in args:
            raise subprocess.CalledProcessError(1, args)
        if args[0] == "git":
            real_check(*args)

    monkeypatch.setattr(finish, "check", simulate)
    with pytest.raises(subprocess.CalledProcessError) as stopped:
        finish.main()
    assert failure in stopped.value.cmd
    assert git("rev-parse", "HEAD") == base
    failure = "push"
    with pytest.raises(subprocess.CalledProcessError) as stopped:
        finish.main()
    assert failure in stopped.value.cmd
    commit = git("rev-parse", "HEAD")
    assert commit != base
    assert git("ls-remote", "origin", "main").startswith(base)
    failure = None
    monkeypatch.setattr(finish.sys, "argv", ["finish", "--retry"])
    finish.main()
    assert git("ls-remote", "origin", "main").startswith(commit)
    assert git("show", "HEAD:CHANGELOG.md").count("验证自动上传") == 1
