"""The documented `hpcadv` command (wrapper script) must work from any directory."""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd="/"):
    return subprocess.run([str(ROOT / "hpcadv"), *args], capture_output=True, text=True, cwd=cwd, timeout=120)


def test_wrapper_is_executable_and_shows_help():
    assert (ROOT / "hpcadv").stat().st_mode & 0o111
    r = run("--help")
    assert r.returncode == 0 and "doctor" in r.stdout and "wizard" in r.stdout


def test_wrapper_works_from_another_directory():
    r = run("versions", "--json", cwd="/tmp")
    assert r.returncode in (0, 1)
    assert "gcc" in json.loads(r.stdout)["local"]
