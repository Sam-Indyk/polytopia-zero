"""Keep a training run going through crashes, on Windows or Linux.

    python scripts/launch.py --config configs/run7.json --out checkpoints_run8

Starts `polytrain.train_league --auto-resume` with the flags in the config and,
if it dies or hangs, starts it again from its last save. Flags after these
override the config, such as `--iters 200`. Everything it prints also goes to
`<out>/launch.log`. Run the same command at login or boot (Task Scheduler on
Windows, `crontab` with @reboot on Linux) and the run survives a reboot too.

It gives up after several failures in a row with nothing saved in between, since
those are not bad luck. Ctrl-C stops the run for good; it loses what came after
the last save.

`train_overnight.ps1` is the older, Windows-only form of this. It also keeps the
machine awake, which this does not: turn off sleep before a long run.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path


def once(cmd: list[str], log, stall: float) -> int | None:
    """Runs `cmd`, copying its output. None if it hung and was killed."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    heard = [time.monotonic()]

    def copy():
        for line in proc.stdout:
            heard[0] = time.monotonic()
            print(line, end="", flush=True)
            log.write(line)
            log.flush()

    reader = threading.Thread(target=copy, daemon=True)
    reader.start()
    hung = False
    try:
        while proc.poll() is None:
            time.sleep(0.2)
            if time.monotonic() - heard[0] > stall:
                hung = True
                proc.kill()
                break
        proc.wait()
    except KeyboardInterrupt:
        # Ctrl-C reaches the trainer too. Give it time to finish.
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
        raise
    finally:
        reader.join(timeout=5)
    return None if hung else proc.returncode


def keep_running(cmd: list[str], out: Path, stall: float, tries: int, pause: float) -> int:
    """0 when the run finished, 1 when it gave up."""
    out.mkdir(parents=True, exist_ok=True)
    save = out / "latest.pt"
    stamp = lambda: save.stat().st_mtime_ns if save.exists() else None
    failures = 0
    with open(out / "launch.log", "a", encoding="utf-8") as log:
        def say(text):
            line = f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

        while True:
            before = stamp()
            say("starting")
            code = once(cmd, log, stall)
            if code == 0:
                say("finished")
                return 0
            failures = 1 if stamp() != before else failures + 1
            why = f"no output for {stall / 60:.0f} minutes" if code is None else f"exit code {code}"
            if failures >= tries:
                say(f"stopped ({why}); giving up after {failures} failures with nothing saved")
                return 1
            say(f"stopped ({why}); starting again in {pause:.0f} s")
            time.sleep(pause)


def flags(config: dict) -> list[str]:
    """{"max-turns": 0, "league-scripted": true} as command-line flags."""
    out = []
    for name, value in config.items():
        if value is True:
            out.append(f"--{name}")
        elif value is not False:
            out += [f"--{name}", str(value)]
    return out


def hold(out: Path):
    """Keeps a second launcher out of this directory until this one ends."""
    out.mkdir(parents=True, exist_ok=True)
    f = open(out / "launch.lock", "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"{out} is already in use by another run")
    return f


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                epilog="Other flags go to polytrain.train_league.")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stall-minutes", type=float, default=60,
                   help="restart if nothing is printed for this long")
    p.add_argument("--tries", type=int, default=5)
    p.add_argument("--pause", type=float, default=20, help="seconds between tries")
    a, rest = p.parse_known_args()
    config = json.loads(Path(a.config).read_text())
    cmd = [sys.executable, "-u", "-m", "polytrain.train_league", *flags(config), *rest,
           "--out", a.out, "--auto-resume"]
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    lock = hold(Path(a.out))
    try:
        sys.exit(keep_running(cmd, Path(a.out), a.stall_minutes * 60, a.tries, a.pause))
    except KeyboardInterrupt:
        sys.exit(130)
    finally:
        lock.close()


if __name__ == "__main__":
    main()
