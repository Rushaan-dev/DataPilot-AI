from __future__ import annotations

import importlib
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
REQUIRED = {
    "streamlit": "streamlit",
    "pandas": "pandas",
    "numpy": "numpy",
    "plotly": "plotly",
    "requests": "requests",
    "dotenv": "python-dotenv",
    "openpyxl": "openpyxl",
    "pytest": "pytest",
}

print("Python:", sys.version.split()[0])
failed = False
for module, package in REQUIRED.items():
    try:
        imported = importlib.import_module(module)
        version = getattr(imported, "__version__", "installed")
        print(f"[OK] {package}: {version}")
    except Exception as exc:
        failed = True
        print(f"[MISSING] {package}: {exc}")

for path in ROOT.rglob("*.py"):
    if ".venv" in path.parts:
        continue
    try:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    except Exception as exc:
        failed = True
        print(f"[SYNTAX ERROR] {path.relative_to(ROOT)}: {exc}")

sample = ROOT / "data" / "sample_sales_data.csv"
if not sample.exists() or sample.stat().st_size == 0:
    failed = True
    print("[MISSING] Built-in sample dataset")
else:
    print("[OK] Built-in sample dataset")

if not failed:
    print("\\nRunning automated tests...")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")],
        cwd=ROOT,
    )
    if result.returncode != 0:
        failed = True

if failed:
    print("\\nPreflight check failed. Review the messages above.")
    sys.exit(1)

print("\\nAll preflight checks passed.")
