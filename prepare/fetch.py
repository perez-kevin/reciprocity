"""Download every public input listed in MANIFEST.json into data/raw/ and check SHA-256 checksums.

    python3 prepare/fetch.py            # inputs of the main analyses (~5 GB)
    python3 prepare/fetch.py --drugs    # inputs of the drug analyses, Fig. S4 (~24 GB; LINCS level 5 is 21 GB)

Files already present are checked, not downloaded again. Some sources serve only their current
release (GO, SGD, CORUM, Complex Portal, UniProt); for those a checksum mismatch is reported as a
warning, because a newer release can change results slightly. The checksums are those of the files
used for the manuscript.
"""
import hashlib, json, sys, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "data/raw"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    bad = []
    manifest = "MANIFEST_drugs.json" if "--drugs" in sys.argv else "MANIFEST.json"
    for e in json.load(open(HERE / manifest)):
        dest = RAW / e["dest"]
        if not dest.exists() and e.get("manual"):
            print("MANUAL  " + e["dest"] + ": " + e["manual"]); continue
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            print("downloading", e["dest"], flush=True)
            req = urllib.request.Request(e["url"], headers={"User-Agent": "reciprocity-fetch"})
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
                while b := r.read(1 << 20):
                    f.write(b)
            tmp.rename(dest)
        ok = sha256(dest) == e["sha256"]
        print(("ok      " if ok else "CHANGED ") + e["dest"])
        if not ok:
            bad.append(e["dest"])
    if bad:
        print("\nchecksum differs from the manuscript's copy (newer release?):", *bad, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
