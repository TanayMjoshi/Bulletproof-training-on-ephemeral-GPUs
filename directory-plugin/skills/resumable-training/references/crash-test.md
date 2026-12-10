# The crash test

Runs a job three times (to the end, killed, restarted) and compares all output files. The skill explains how to call it.

Write the code block below, complete and unchanged, to `crash_test.py`.

```python
#!/usr/bin/env python3
"""
crash_test.py: prove that a job resumes to the same result as an uninterrupted run.

It runs your command three times, each in its own process:
  A. to the end, into the folder "uninterrupted";
  B. with the environment variable CRASH_AT set, so the job kills itself in the
     middle, into the folder "killed";
  C. the same command again on the folder "killed", which must resume and finish.
Then it compares the two folders. Every file of A must exist in B with the
same bytes; for results.json the keys given with --ignore are left out
(run times, dates, host names).

Your job script must do two things:
  * take its output folder from the command line, written here as {out};
  * die without clean-up when CRASH_AT is set:
        CRASH_AT = int(os.environ.get("CRASH_AT", "0"))
        ...
        if CRASH_AT and epoch == CRASH_AT:
            os._exit(1)

Usage (small settings, a local folder, seconds not hours):
    python crash_test.py --crash-at 3 -- python train.py --epochs 6 --out {out}
    python crash_test.py --crash-at 3 --ignore seconds --ignore finished -- python ...

Exit code 0 means the job passed. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def run(cmd: list[str], out: Path, crash_at: int = 0) -> int:
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    env.pop("CRASH_AT", None)
    if crash_at:
        env["CRASH_AT"] = str(crash_at)
    filled = [part.replace("{out}", str(out)) for part in cmd]
    print("run: " + ("CRASH_AT=%d " % crash_at if crash_at else "") + " ".join(filled), flush=True)
    return subprocess.call(filled, env=env)


def drop(obj, keys: set[str]):
    if isinstance(obj, dict):
        return {k: drop(v, keys) for k, v in obj.items() if k not in keys}
    if isinstance(obj, list):
        return [drop(v, keys) for v in obj]
    return obj


def files(root: Path) -> dict[str, Path]:
    return {str(p.relative_to(root)): p for p in sorted(root.rglob("*")) if p.is_file()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--crash-at", type=int, required=True,
                    help="value of CRASH_AT for the killed run (must be at least 1)")
    ap.add_argument("--ignore", action="append", default=[],
                    help="key of results.json that may differ (repeatable)")
    ap.add_argument("--skip-file", action="append", default=[],
                    help="file name that may differ, for example a log (repeatable)")
    ap.add_argument("--work", dest="folder", default=None,
                    help="folder for the test (default: a temporary one)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- your command, with {out}")
    args = ap.parse_args()
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd or not any("{out}" in part for part in cmd):
        ap.error("give the command after --, with {out} where the output folder goes")
    if args.crash_at < 1:
        ap.error("--crash-at must be at least 1")

    work = Path(args.folder) if args.folder else Path(tempfile.mkdtemp(prefix="crash_test_"))
    a, b = work / "uninterrupted", work / "killed"
    for d in (a, b):
        if d.exists():
            shutil.rmtree(d)

    problems: list[str] = []
    if run(cmd, a) != 0:
        print("FAIL: the uninterrupted run did not finish")
        return 1
    if not (a / "results.json").exists():
        print("FAIL: the uninterrupted run wrote no results.json (the done marker)")
        return 1

    if run(cmd, b, crash_at=args.crash_at) == 0:
        problems.append("the run with CRASH_AT set finished normally: the job does not "
                        "read CRASH_AT, or it has fewer epochs than --crash-at")
    if (b / "results.json").exists():
        problems.append("results.json exists after the kill: the done marker is not written last")
    if not any(b.rglob("*")):
        problems.append("the killed run left nothing in its folder: there is no checkpoint "
                        "to resume from (crash later, or checkpoint more often)")

    if run(cmd, b) != 0:
        problems.append("the restarted run did not finish")

    fa, fb = files(a), files(b)
    for name, pa in fa.items():
        if Path(name).name in args.skip_file:
            continue
        if name not in fb:
            problems.append(f"{name}: missing after the resume")
        elif name == "results.json":
            ignore = set(args.ignore)
            ra, rb = (drop(json.loads(p.read_text()), ignore) for p in (pa, fb[name]))
            if ra != rb:
                keys = sorted(k for k in set(ra) | set(rb) if ra.get(k) != rb.get(k)) \
                    if isinstance(ra, dict) and isinstance(rb, dict) else []
                problems.append(f"results.json differs (top-level keys: {keys})")
        elif pa.read_bytes() != fb[name].read_bytes():
            problems.append(f"{name}: differs after the resume")
    for name in fb:
        if name not in fa and Path(name).name not in args.skip_file:
            problems.append(f"{name}: left over after the resume, not in the uninterrupted run")

    if problems:
        print("\nFAIL: the resumed run is not the same as the uninterrupted one")
        for p in problems:
            print("  - " + p)
        print(f"folders kept for inspection: {work}")
        return 1
    print(f"\nPASS: killed before unit {args.crash_at + 1}, resumed, "
          f"{len(fa)} file(s) identical to the uninterrupted run")
    if not args.folder:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```
