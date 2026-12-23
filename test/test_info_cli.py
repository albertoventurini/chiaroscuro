#!/usr/bin/env python3
"""`chiaroscuro --info` prints the file's details and exits (Bug 15).

Runs the real binary, because the choice between the window and the headless
path is made in main(). The window must never open: SDL gets a video driver
that does not exist, so a wrong turn fails at once, even on a desktop.

Usage: test_info_cli.py --binary build/chiaroscuro --raw <file>
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(HERE, "golden"))
from golden_exports import write_test_tiff  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--raw", required=True)
    a = ap.parse_args()

    env = dict(os.environ, SDL_VIDEODRIVER="none", SDL_VIDEO_DRIVER="none")
    failures = []

    def check(name, args, code, stdout_has="", stderr_has=""):
        """Run the binary; check exit code, output and that no file appears."""
        before = sorted(os.listdir(work))
        try:
            p = subprocess.run([os.path.abspath(a.binary)] + args, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, timeout=30)
        except subprocess.TimeoutExpired:
            failures.append(f"{name}: did not exit")
            return None
        if p.returncode != code:
            failures.append(f"{name}: exit {p.returncode}, expected {code}: "
                            f"{p.stderr.strip()[-300:]}")
        if stdout_has not in p.stdout:
            failures.append(f"{name}: no '{stdout_has}' in stdout")
        if stderr_has not in p.stderr:
            failures.append(f"{name}: no '{stderr_has}' in stderr")
        if sorted(os.listdir(work)) != before:
            failures.append(f"{name}: files changed: {os.listdir(work)}")
        return p.stdout

    with tempfile.TemporaryDirectory() as work:
        raw = os.path.join(work, "photo" + os.path.splitext(a.raw)[1])
        shutil.copyfile(a.raw, raw)
        tif = os.path.join(work, "photo.tif")
        write_test_tiff(tif, 48, 32)
        missing = os.path.join(work, "missing.ORF")

        for kind, path, text in (("raw", raw, "Camera:"),
                                 ("tiff", tif, "48x32")):
            alone = check(f"{kind}", ["--info", path], 0, text)
            headless = check(f"{kind} --no-gui",
                             ["--no-gui", "--info", path], 0, text)
            if alone != headless:
                failures.append(f"{kind}: --no-gui changes the output")

        check("missing file", ["--info", missing], 1, stderr_has="Error:")
        check("no file", ["--info"], 1,
              stderr_has="--info requires an input file")
        check("no file --no-gui", ["--info", "--no-gui"], 1,
              stderr_has="--info requires an input file")

    for f in failures:
        print("FAIL", f)
    if not failures:
        print("PASS")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
