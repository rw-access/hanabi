"""Prepare external assets outside the repository. No third-party weights are distributed here."""

import argparse
import hashlib
from pathlib import Path
import urllib.request
import zipfile


REVISION = "415804b531447bb4b8adb12100f994d588589cd8"
BASE = f"https://raw.githubusercontent.com/facebookresearch/hanabi_SAD/{REVISION}/"
SOURCES = (
    (
        "pyhanabi/tools/obl_model.py",
        "sad-obl_model.py",
        "56535be95e1675ac5528c94bd1a316501c8ca3a3709ed4c43c8b952e8a1e2205",
    ),
    ("pyhanabi/r2d2.py", "sad-r2d2.py", "247b6ee2f2271044d28bd6690e75436d9857f56b269fde4366bac45da2a82a00"),
)
MEMBERS = (
    (
        "op/sad-aux/M1.pthw",
        "sad-aux-M1.pthw",
        "ed105dec9c7f62a0c0013169d8cc08bd2fac5602fc78f6c6955a2882779670ac",
    ),
    (
        "op/sad-aux-op/M1.pthw",
        "sad-aux-op-M1.pthw",
        "0ca92a9ca620f1f593b49b090b516262559576e0deb4f5c81b74815727d82d4d",
    ),
)


def store(path, data, fingerprint):
    if hashlib.sha256(data).hexdigest() != fingerprint:
        raise ValueError(f"Published file digest differs for {path.name}")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Different file already present at {path.name}")
    else:
        with path.open("xb") as handle:
            handle.write(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--op-archive", type=Path, help="Local official op.zip, if benchmarking SAD")
    args = p.parse_args()
    args.assets.mkdir(parents=True, exist_ok=True)
    for url, filename, digest in SOURCES:
        with urllib.request.urlopen(BASE + url, timeout=60) as source:
            store(args.assets / filename, source.read(), digest)
    with urllib.request.urlopen("https://dl.fbaipublicfiles.com/hanabi_op/obl.zip", timeout=120) as source:
        data = source.read()
    store(args.assets / "obl.zip", data, "25f20cc8912bcd8eee86a59badd2e063ffb557412b88626314631223851eea79")
    if args.op_archive is not None:
        with zipfile.ZipFile(args.op_archive) as z:
            for member, filename, digest in MEMBERS:
                store(args.assets / filename, z.read(member), digest)


if __name__ == "__main__":
    main()
