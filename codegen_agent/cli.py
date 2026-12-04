from __future__ import annotations

import argparse
import difflib
import subprocess
import sys
from pathlib import Path

from .agent import FileChange, apply_changes, generate


def _git(workspace: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=workspace,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        message = result.stderr.strip() or result.stdout.strip() or "unknown Git error"
        raise RuntimeError(f"git {' '.join(args)} failed: {message}")
    return result.stdout.strip()


def _commit_and_push(workspace: Path, changes: list[FileChange], push: bool) -> None:
    _git(workspace, "rev-parse", "--show-toplevel")
    branch = _git(workspace, "branch", "--show-current") if push else ""
    if push and branch.lower() in {"main", "master"}:
        raise RuntimeError("Refusing to push directly from main/master. Switch to a feature branch and retry.")
    staged = subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=workspace,
        check=False,
        capture_output=True,
        text=True,
    )
    if staged.returncode == 1:
        raise RuntimeError("The Git index is not clean. Commit or unstage existing staged changes first.")
    if staged.returncode:
        raise RuntimeError(f"Could not inspect the Git index: {staged.stderr.strip() or 'unknown Git error'}")
    _git(workspace, "add", "--", *(change.path for change in changes))
    _git(workspace, "commit", "-m", "Add locally generated code")
    if push:
        _git(workspace, "push", "--set-upstream", "origin", "HEAD")


def _print_diff(workspace: Path, changes: list[FileChange]) -> None:
    for change in changes:
        target = workspace / Path(change.path)
        old_lines = target.read_text(encoding="utf-8").splitlines(keepends=True) if target.exists() else []
        new_lines = change.content.splitlines(keepends=True)
        sys.stdout.writelines(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{change.path}",
                tofile=f"b/{change.path}",
            )
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-codegen",
        description="Generate code locally with Ollama; no source files are sent to a cloud API.",
    )
    parser.add_argument("task", help="Describe the code you want generated.")
    parser.add_argument("--workspace", type=Path, default=Path.cwd(), help="Workspace to inspect and edit (default: current directory).")
    parser.add_argument("--model", default="qwen2.5-coder:7b", help="Ollama model name.")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434", help="Local Ollama URL (loopback only).")
    parser.add_argument("--dry-run", action="store_true", help="Print the proposed diff without writing files.")
    parser.add_argument("--commit", action="store_true", help="Commit generated files after applying them.")
    parser.add_argument("--push", action="store_true", help="Commit and push generated files to origin (feature branches only).")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dry_run and (args.commit or args.push):
        parser.error("--dry-run cannot be combined with --commit or --push.")

    workspace = args.workspace.expanduser().resolve()
    try:
        summary, changes = generate(
            workspace=workspace,
            task=args.task,
            model=args.model,
            ollama_url=args.ollama_url,
        )
        if not changes:
            print(summary or "The model returned no files.")
            return 0
        print(summary or f"Generated {len(changes)} file(s).")
        if args.dry_run:
            _print_diff(workspace, changes)
            return 0
        apply_changes(workspace, changes)
        print(f"Applied {len(changes)} file(s) in {workspace}")
        if args.commit or args.push:
            _commit_and_push(workspace, changes, push=args.push)
            print("Committed generated files.")
            if args.push:
                print("Pushed to origin.")
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
