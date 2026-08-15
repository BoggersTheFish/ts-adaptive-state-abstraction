#!/usr/bin/env python3
from __future__ import annotations

import gzip
import io
import json
import tarfile
from pathlib import Path

from release_manifest import MANIFEST, ROOT, verify_manifest


OUTPUT = ROOT.parent / "ts-adaptive-state-abstraction-v0.2.0.tar.gz"
PREFIX = Path("ts-adaptive-state-abstraction-v0.2.0")


def normalized_info(path: Path, archive_name: Path) -> tuple[tarfile.TarInfo, bytes]:
    data = path.read_bytes()
    info = tarfile.TarInfo(archive_name.as_posix())
    info.size = len(data)
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mode = 0o755 if path.parent.name == "scripts" and path.suffix == ".py" else 0o644
    return info, data


def main() -> None:
    verification = verify_manifest()
    if not verification["verified"]:
        raise RuntimeError(f"release manifest failed: {verification['failures']}")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    paths = [ROOT / row["path"] for row in manifest["files"]] + [MANIFEST]
    with OUTPUT.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as archive:
                for path in sorted(paths, key=lambda item: item.relative_to(ROOT).as_posix()):
                    relative = path.relative_to(ROOT)
                    info, data = normalized_info(path, PREFIX / relative)
                    archive.addfile(info, io.BytesIO(data))
    print(OUTPUT)
    print(__import__("hashlib").sha256(OUTPUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
