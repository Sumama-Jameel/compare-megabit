#!/usr/bin/env python3
"""Fetch CommitPackFT python subset (data.jsonl) + line_count.txt via curl.

Sequential, resumable, logged. Writes into data/commitpackft_python/ and
data/commitpackft_meta/.
"""

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE = "https://huggingface.co/datasets/bigcode/commitpackft/resolve/main"
TARGETS = [
    (os.path.join(ROOT, "data", "commitpackft_python", "data.jsonl"), BASE + "/data/python/data.jsonl"),
    (os.path.join(ROOT, "data", "commitpackft_meta", "line_count.txt"), BASE + "/line_count.txt"),
]


def main():
    for dest, url in TARGETS:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print("have %s (%d bytes)" % (dest, os.path.getsize(dest)), flush=True)
            continue
        ok = False
        for attempt in range(1, 6):
            rc = subprocess.run(
                ["curl", "-L", "--retry", "5", "--retry-all-errors", "-C", "-",
                 "-o", dest, "-sS", "--show-error", url]
            ).returncode
            if rc == 0 and os.path.exists(dest) and os.path.getsize(dest) > 0:
                ok = True
                break
            print("  attempt %d failed (rc=%d); retrying" % (attempt, rc), flush=True)
            time.sleep(8 * attempt)
        if not ok:
            print("FAILED %s" % dest, flush=True)
            sys.exit(2)
        print("done %s" % dest, flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
