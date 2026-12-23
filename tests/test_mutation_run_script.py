import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_script", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git(repo, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True)


def write(repo, path, text):
    file = repo / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8")


FUNCTION = "def f():\n    return 1\n"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository whose ``base`` branch has three modules; HEAD is on another branch."""
    git(tmp_path, "init", "-q", "-b", "base")
    for path in ("src/pkg/a.py", "src/pkg/sub/b.py", "src/pkg/sub/__init__.py"):
        write(tmp_path, path, FUNCTION)
    write(tmp_path, "tests/test_a.py", FUNCTION)
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "base")
    git(tmp_path, "switch", "-q", "-c", "work")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def commit(repo):
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "change")


@pytest.fixture
def mutmut_calls(monkeypatch):
    """The script module, with mutmut replaced by a recorder that exits with status 3."""
    script = load_script("mutation_run")
    calls = []

    def fake(patterns, max_children):
        calls.append((patterns, max_children))
        return 3

    monkeypatch.setattr(script, "run_mutmut", fake)
    return script, calls


def test_only_the_changed_modules_are_mutated(repo, mutmut_calls):
    script, calls = mutmut_calls
    write(repo, "src/pkg/sub/b.py", FUNCTION + "\n\ndef g():\n    return 2\n")
    write(repo, "src/pkg/new.py", FUNCTION)
    write(repo, "tests/test_a.py", "")
    commit(repo)

    assert script.main(["--base", "base"]) == 3  # the status of mutmut

    assert calls == [(["pkg.new.x*", "pkg.sub.b.x*"], None)]


def test_a_changed_package_init_is_named_after_the_package(repo, mutmut_calls):
    script, calls = mutmut_calls
    write(repo, "src/pkg/sub/__init__.py", FUNCTION + "\n# changed\n")
    commit(repo)

    script.main(["--base", "base"])

    assert calls == [(["pkg.sub.x*"], None)]


def test_changes_made_on_the_base_after_branching_do_not_count(repo, mutmut_calls):
    script, calls = mutmut_calls
    write(repo, "src/pkg/a.py", FUNCTION + "\n# mine\n")
    commit(repo)
    git(repo, "switch", "-q", "base")
    write(repo, "src/pkg/sub/b.py", FUNCTION + "\n# theirs\n")
    commit(repo)
    git(repo, "switch", "-q", "work")

    script.main(["--base", "base"])

    assert calls == [(["pkg.a.x*"], None)]


def test_a_renamed_module_counts_with_its_new_name_and_a_deleted_one_does_not(repo, mutmut_calls):
    script, calls = mutmut_calls
    git(repo, "mv", "src/pkg/a.py", "src/pkg/z.py")
    git(repo, "rm", "-q", "src/pkg/sub/b.py")
    commit(repo)

    script.main(["--base", "base"])

    assert calls == [(["pkg.z.x*"], None)]


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("tests/test_a.py", ""),
        ("src/pkg/data.txt", "x"),
        ("src/pkg/constants.py", "ANSWER = 42\n"),  # mutmut only mutates functions
    ],
)
def test_nothing_to_mutate_is_a_success_without_running_mutmut(
    repo, mutmut_calls, capsys, path, text
):
    script, calls = mutmut_calls
    write(repo, path, text)
    commit(repo)

    assert script.main(["--base", "base"]) == 0

    assert calls == []
    assert "nothing to mutate" in capsys.readouterr().out


def test_methods_and_async_functions_count_as_functions(repo, mutmut_calls):
    script, calls = mutmut_calls
    write(repo, "src/pkg/m.py", "class C:\n    def f(self):\n        return 1\n")
    write(repo, "src/pkg/n.py", "async def f():\n    return 1\n")
    commit(repo)

    script.main(["--base", "base"])

    assert calls == [(["pkg.m.x*", "pkg.n.x*"], None)]


def test_without_a_base_everything_is_mutated(repo, mutmut_calls):
    script, calls = mutmut_calls

    assert script.main(["--max-children", "2"]) == 3

    assert calls == [([], 2)]


def test_an_unknown_base_is_an_error_and_not_an_empty_run(repo, mutmut_calls):
    script, calls = mutmut_calls

    with pytest.raises(SystemExit, match="no-such-ref"):
        script.main(["--base", "no-such-ref"])

    assert calls == []


@pytest.mark.parametrize(
    ("patterns", "max_children", "arguments"),
    [([], None, []), (["pkg.a.x*"], 2, ["--max-children", "2", "pkg.a.x*"])],
)
def test_the_mutmut_command(monkeypatch, patterns, max_children, arguments):
    script = load_script("mutation_run")
    commands = []

    def fake_run(command, **options):
        commands.append(command)
        return subprocess.CompletedProcess(command, 5)

    monkeypatch.setattr(script.subprocess, "run", fake_run)

    assert script.run_mutmut(patterns, max_children) == 5
    ((program, *rest),) = commands
    # Not ``python -m mutmut``: its worker processes cannot start that way on Windows.
    assert Path(program).stem == "mutmut"
    assert Path(program).parent == Path(sys.executable).parent
    assert rest == ["run", *arguments]


def test_the_report_says_so_when_no_mutants_were_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["mutation_report.py"])

    assert load_script("mutation_report").main() == 0

    assert "No mutants were run" in capsys.readouterr().out
