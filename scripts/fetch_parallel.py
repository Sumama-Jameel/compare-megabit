#!/usr/bin/env python3
"""Range-parallel downloader for the big files in results/_manifests.json.

Downloads each remaining file in N parallel byte ranges, concatenates,
verifies sizes against the manifest. Run with nohup+setsid in background.
"""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
PARTS = 4


def download_range(url, start, end, dest):
    for attempt in range(1, 6):
        rc = subprocess.run(
            ["curl", "-sL", "--http1.1", "--retry", "3", "--retry-all-errors",
             "-r", "%d-%d" % (start, end), "-C", "-", "-o", dest, "-sS", "--show-error", url]
        ).returncode
        want = end - start + 1
        if rc == 0 and os.path.exists(dest) and os.path.getsize(dest) == want:
            return True
        time.sleep(5 * attempt)
    return False


def fetch(key):
    manifests = json.load(open(os.path.join(ROOT, "results", "_manifests.json")))
    m = manifests[key]
    outdir = os.path.join(DATA, key)
    os.makedirs(outdir, exist_ok=True)
    for f in m["files"]:
        dest = os.path.join(outdir, f["filename"])
        size = f["size"]
        if os.path.exists(dest) and os.path.getsize(dest) == size:
            print("have %s" % dest, flush=True)
            continue
        tmpdest = dest + ".parts"
        subprocess.run(["rm", "-rf", tmpdest])
        os.makedirs(tmpdest)
        t0 = time.time()
        step = (size + PARTS - 1) // PARTS
        ranges = [(i * step, min((i + 1) * step - 1, size - 1)) for i in range(PARTS) if i * step < size]
        print("get %s (%.0f MB, %d parts)" % (f["filename"], size / 1e6, len(ranges)), flush=True)
        futures = {}
        with ThreadPoolExecutor(max_workers=len(ranges)) as ex:
            for i, (a, b) in enumerate(ranges):
                futures[ex.submit(download_range, f["url"], a, b, os.path.join(tmpdest, "%05d.part" % i))] = i
            ok = True
            for fut in futures:
                if not fut.result():
                    ok = False
        if not ok:
            print("FAILED parts for %s" % f["filename"], flush=True)
            return 2
        with open(dest, "wb") as out:
            for i in range(len(ranges)):
                with open(os.path.join(tmpdest, "%05d.part" % i), "rb") as fh:
                    while True:
                        chunk = fh.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
        if os.path.getsize(dest) != size:
            print("SIZE MISMATCH %s" % dest, flush=True)
            return 2
        subprocess.run(["rm", "-rf", tmpdest])
        print("done %s in %.0fs (%.1f MB/s)" % (f["filename"], time.time() - t0, size / 1e6 / (time.time() - t0)), flush=True)
    return 0


if __name__ == "__main__":
    keys = sys.argv[1:] or ["swe_smith_traj_tool"]
    for key in keys:
        rc = fetch(key)
        if rc:
            sys.exit(rc)
    print("ALL DONE", flush=True)
