"""Download the published coordinate dataset; no videos or pose extraction required."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "data_stickfigure_coordinates_sitting.zip": "ecab1c6508b0f92d92690ac2f50f8b97",
    "data_clinical_scoring.xlsx": "27dd49252b99f96d698c311e2108064f",
    "README_data_clinical_scoring.xlsx": "444deaa4bf91d707770fabc5c14712f2",
    "README.txt": "c18e45e25bf33c2d570f6685051d67e6",
}


def download(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = destination / name
        if not path.exists() or hashlib.md5(path.read_bytes()).hexdigest() != expected:
            url = f"https://zenodo.org/records/5638470/files/{name}?download=1"
            print(f"Downloading {name}", flush=True)
            request = urllib.request.Request(url, headers={"User-Agent": "MODYS-student-project/1.0"})
            temporary = path.with_suffix(path.suffix + ".part")
            with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as out:
                shutil.copyfileobj(response, out)
            if hashlib.md5(temporary.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch: {name}; incomplete download retained as {temporary}")
            temporary.replace(path)
        print(f"Verified {name}", flush=True)
        if name.endswith(".zip"):
            with zipfile.ZipFile(path) as archive:
                # The published ZIP has flat entries, despite its descriptive filename.
                extraction_root = destination / Path(name).stem
                extraction_root.mkdir(parents=True, exist_ok=True)
                for member in archive.infolist():
                    relative = PurePosixPath(member.filename)
                    if relative.is_absolute() or ".." in relative.parts or "\\" in member.filename:
                        raise ValueError(f"Unsafe archive member: {member.filename}")
                    target = (extraction_root / member.filename).resolve()
                    if not target.is_relative_to(extraction_root.resolve()):
                        raise ValueError(f"Archive member outside data directory: {member.filename}")
                archive.extractall(extraction_root)
    (destination / "provenance.json").write_text(json.dumps({
        "record": "https://zenodo.org/records/5638470", "version": "v1",
        "checksums_md5": FILES,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "raw")
    download(parser.parse_args().output)
