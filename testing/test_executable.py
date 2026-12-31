#!/usr/bin/env python3
"""Embed and extract a message with a packaged HStego executable.

Usage: python3 testing/test_executable.py dist/hstego-*

Only the standard library is used, so that the test does not depend on the
packages bundled in the executable.
"""

import glob
import os
import subprocess
import sys
import tempfile
import time

# The Windows executable is built without a console: a shell may not wait for
# it, and an unhandled error opens a dialog. subprocess waits for it, and the
# timeout turns a blocked dialog into a failure.
TIMEOUT = 300

TESTING = os.path.dirname(os.path.abspath(__file__))
MESSAGE = os.path.join(TESTING, "input-secret-small.txt")
COVERS = ["cover.png", "cover_color.png", "cover.jpg", "cover_color.jpg"]


def read(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return f.read()


def run(executable, log_path, *args):
    """Run a command. Returns None if it succeeds, or a description of the error."""
    # The output goes to a file: with a pipe, a child process that outlives the
    # timeout would keep it open and block this script.
    with open(log_path, "wb") as log:
        try:
            rc = subprocess.run([executable, *args], stdin=subprocess.DEVNULL,
                                stdout=log, stderr=log, timeout=TIMEOUT).returncode
        except subprocess.TimeoutExpired:
            return f"{args[0]}: no answer in {TIMEOUT} s"
    if rc != 0:
        output = read(log_path).decode(errors="replace").strip()
        return f"{args[0]}: exit code {rc}\n{output}"
    return None


def check(executable, cover, tmp):
    name, ext = os.path.splitext(cover)
    cover = os.path.join(TESTING, cover)
    stego = os.path.join(tmp, f"{name}-stego{ext}")
    output = os.path.join(tmp, f"{name}{ext}.out")
    wrong = os.path.join(tmp, f"{name}{ext}.wrong")
    log = os.path.join(tmp, "log.txt")
    message = read(MESSAGE)

    error = run(executable, log, "embed", MESSAGE, cover, stego, "p4ssw0rd")
    if error:
        return error
    if not read(stego):
        return "embed: no stego image"
    if read(stego) == read(cover):
        return "embed: the stego image is identical to the cover"

    error = run(executable, log, "extract", stego, output, "p4ssw0rd")
    if error:
        return error
    if read(output) != message:
        return "extract: the message is different from the original"

    # The exit code is not checked: only that the message is not recovered.
    error = run(executable, log, "extract", stego, wrong, "wrong")
    if error and "no answer" in error:
        return "wrong password: " + error
    if read(wrong) == message:
        return "extract: the message is recovered with a wrong password"
    return None


def main():
    # PowerShell does not expand wildcards.
    found = [path for arg in sys.argv[1:] for path in glob.glob(arg)]
    if len(found) != 1:
        sys.exit(f"Expected one executable, found: {found}")
    executable = os.path.abspath(found[0])
    print("Executable:", os.path.basename(executable), flush=True)

    failed = 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for i, cover in enumerate(COVERS, 1):
            start = time.time()
            error = check(executable, cover, tmp)
            failed += error is not None
            print(f"[{i}/{len(COVERS)}] {cover}: {error or 'OK'} "
                  f"({time.time() - start:.0f} s)", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
