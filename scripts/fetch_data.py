#!/usr/bin/env python3
"""Download dataset parquet files listed in results/_manifests.json via curl.

Sequential, resumable, logged. Writes into data/<key>/.
"""

import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")

KEYS = ["toolace", "swe_gym_tasks", "swe_gym_traj", "swe_smith_tasks", "swe_smith_traj_tool"]


def main():
    manifests = json.load(open(os.path.join(ROOT, "results", "_manifests.json")))
    for key in KEYS:
        m = manifests[key]
        outdir = os.path.join(DATA, key)
        os.makedirs(outdir, exist_ok=True)
        for f in m["files"]:
            dest = os.path.join(outdir, f["filename"])
            if os.path.exists(dest) and os.path.getsize(dest) == f["size"]:
                print("have %s (%d bytes)" % (dest, f["size"]), flush=True)
                continue
            print("get %s -> %s" % (f["url"], dest), flush=True)
            ok = False
            for attempt in range(1, 6):
                rc = subprocess.run(
                    [
                        "curl", "-L", "--http1.1", "--retry", "5", "--retry-all-errors",
                        "-C", "-", "-o", dest, "-sS", "--show-error", f["url"],
                    ]
                ).returncode
                if rc == 0 and os.path.exists(dest) and os.path.getsize(dest) == f["size"]:
                    ok = True
                    break
                print("  attempt %d failed (rc=%d); retrying" % (attempt, rc), flush=True)
                time.sleep(8 * attempt)
            if not ok:
                print("FAILED %s after retries" % f["filename"], flush=True)
                sys.exit(2)
        print("done %s" % key, flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
