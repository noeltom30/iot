"""Check study prerequisites without importing scientific packages or using the network."""
from importlib.util import find_spec
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("numpy", "pandas", "scipy", "sklearn", "openpyxl", "matplotlib",
            "yaml", "joblib", "shap", "lime", "pytest")
FILES = {
    "data_stickfigure_coordinates_sitting.zip": "ecab1c6508b0f92d92690ac2f50f8b97",
    "data_clinical_scoring.xlsx": "27dd49252b99f96d698c311e2108064f",
    "README_data_clinical_scoring.xlsx": "444deaa4bf91d707770fabc5c14712f2",
    "README.txt": "c18e45e25bf33c2d570f6685051d67e6",
}


def check():
    packages = {name: find_spec(name) is not None for name in REQUIRED}
    files = {}
    for name, expected in FILES.items():
        path = ROOT / "data/raw" / name
        files[name] = ("verified" if hashlib.md5(path.read_bytes()).hexdigest() == expected
                       else "checksum_mismatch") if path.is_file() else "missing"
    coordinates = ROOT / "data/raw/data_stickfigure_coordinates_sitting"
    count = sum(1 for _ in coordinates.rglob("*.csv"))
    return {"python": sys.version, "executable": sys.executable,
            "packages_found": packages, "published_files": files,
            "extracted_coordinate_csv_count": count,
            "ready": all(packages.values()) and all(v == "verified" for v in files.values()) and count > 0,
            "note": "Package discovery does not prove version/ABI compatibility. Run pytest after installation."}


if __name__ == "__main__":
    result = check()
    if "--save" in sys.argv:
        (ROOT / "reports/study_environment_check.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["ready"] else 1)
