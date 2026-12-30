"""The crash supervisor and the sizing rule."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


launch = script("launch")

# Dies three times, saving each time, then finishes.
CRASHES = """
import sys, pathlib
p = pathlib.Path(sys.argv[1]) / "latest.pt"
n = len(p.read_text()) if p.exists() else 0
p.write_text("x" * (n + 1))
sys.exit(0 if n == 3 else 9)
"""


def go(code, out, stall=60.0):
    cmd = [sys.executable, "-u", "-c", code, str(out)]
    result = launch.keep_running(cmd, out, stall, 2, 0)
    return result, (out / "launch.log").read_text()


def test_restarts_while_the_run_makes_progress(tmp_path):
    code, log = go(CRASHES, tmp_path)
    assert (code, log.count("starting\n")) == (0, 4)


def test_gives_up_when_nothing_is_saved(tmp_path):
    code, log = go("raise SystemExit('bad flag')", tmp_path)
    assert (code, log.count("bad flag")) == (1, 2)


def test_restarts_a_hung_run(tmp_path):
    code, log = go("import time; print('hi'); time.sleep(60)", tmp_path, stall=1.5)
    assert (code, log.count("no output")) == (1, 2)


def test_one_launcher_per_directory(tmp_path):
    first = launch.hold(tmp_path)
    with pytest.raises(SystemExit):
        launch.hold(tmp_path)
    first.close()
    launch.hold(tmp_path).close()


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.json")), ids=lambda p: p.name)
def test_configs_hold_real_flags(path):
    text = subprocess.run([sys.executable, "-m", "polytrain.train_league", "--help"],
                          cwd=ROOT, capture_output=True, text=True, check=True).stdout
    for name in json.loads(path.read_text()):
        assert f"--{name} " in text or f"--{name}\n" in text, name


def test_picks_the_biggest_network_that_keeps_up():
    a = dict(play=100, learn=300, weights=1)
    b = dict(play=90, learn=120, weights=5)
    c = dict(play=80, learn=40, weights=9)
    choose = script("size_run").choose
    assert choose([a, b, c]) is b
    assert choose([c, dict(b, learn=50)])["weights"] == 5
