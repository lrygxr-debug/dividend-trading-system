"""完成一次开发任务：验证暂存内容、提交并快进推送。"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from datetime import date

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "https://github.com/lrygxr-debug/dividend-trading-system.git"
RUNTIME = {"cli.py", "pipeline.py", "build_dashboard.py", "dashboard_template.html", "requirements.txt"}


def git(*args):
    return subprocess.check_output(["git", *args], encoding="utf-8").rstrip("\n")


def check(*args):
    subprocess.run(args, check=True)


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def paths(*args):
    return set(git("diff", "--name-only", "-z", "--no-renames", *args).split("\0")) - {""}


def runtime(files):
    return any(f in RUNTIME or f.startswith(("engine/", "config/", "data/")) for f in files)


def summary(files):
    names = sorted(files)
    return "更新 " + "、".join(names[:3]) + (f" 等 {len(names)} 个文件" if len(names) > 3 else "")


def update_log(message):
    log = ROOT / "CHANGELOG.md"
    content = log.read_text(encoding="utf-8")
    heading = "## 未发布\n"
    require(heading in content, "请在 CHANGELOG.md 中保留未发布标题。")
    entry = f"\n- {date.today().isoformat()} {message}\n"
    log.write_text(content.replace(heading, heading + entry, 1), encoding="utf-8")
    check("git", "add", "--", "CHANGELOG.md")


def clean_worktree():
    require(not paths(), "存在未暂存修改，请先核对 git status。")
    require(not git("ls-files", "--others", "--exclude-standard"), "存在未跟踪文件，请先核对 git status。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message", nargs="?", help="一句中文变更说明，省略时按文件名生成")
    parser.add_argument("--retry", action="store_true", help="重新验证并推送已有本地提交")
    args = parser.parse_args()
    os.chdir(ROOT)
    require(git("branch", "--show-current") == "main", "自动上传仅用于 main。")
    require(git("remote", "get-url", "--push", "--all", "origin") == ORIGIN, "请核对 origin 推送地址。")
    for marker in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-merge", "rebase-apply"):
        require(not Path(git("rev-parse", "--git-path", marker)).exists(), "请先完成当前 Git 操作。")
    clean_worktree()
    staged = paths("--cached")
    require(bool(staged) != args.retry, "请先按文件 git add。仅重试已有提交时使用 --retry。")
    check("git", "fetch", "origin", "main")
    base = git("rev-parse", "FETCH_HEAD")
    head = git("rev-parse", "HEAD")
    require(git("merge-base", base, head) == base, "远端已有新提交，请先同步。不会强制推送。")
    require(not args.retry or base != head, "当前已同步。")
    files = staged | paths(base, head)
    require(not any(f.startswith(("data_cache/", "output/", "docs/")) for f in files),
            "检测到生成物，请人工核对。自动发布由 Actions 构建。")
    message = (args.message or summary(staged)).strip()
    require(message and len(message.splitlines()) == 1, "请提供单行变更说明。")
    if staged and "CHANGELOG.md" not in staged:
        update_log(message)
    tree = git("write-tree")
    check("git", "diff", "--cached", "--check", base)
    check(sys.executable, "-m", "pip", "check")
    check(sys.executable, "-X", "utf8", "-m", "pytest", "-q")
    if runtime(files):
        check(sys.executable, "-X", "utf8", "-m", "pytest", "-m", "network", "-q")
    clean_worktree()
    require(git("write-tree") == tree and git("rev-parse", "HEAD") == head
            and git("branch", "--show-current") == "main", "测试期间 Git 状态发生变化，请重新检查。")
    if staged:
        check("git", "commit", "-m", message)
    commit = git("rev-parse", "HEAD")
    require(git("rev-parse", "HEAD^{tree}") == tree, "提交与测试内容不一致，已停止。")
    check("git", "push", "origin", f"{commit}:refs/heads/main")
    print("已同步 main", commit)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(f"流程停止，退出码 {exc.returncode}。请检查上方错误和 git status -sb。")
