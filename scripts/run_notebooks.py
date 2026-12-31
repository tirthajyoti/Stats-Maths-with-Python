"""Execute each teaching notebook in a new kernel; save outputs outside sources."""
import argparse
import os
from pathlib import Path
import shutil
import tempfile
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="artifacts/notebooks")
    parser.add_argument("--ci", action="store_true", help="Use documented small benchmark/training budgets")
    args = parser.parse_args()
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    if args.ci:
        os.environ["NOTEBOOK_CI"] = "1"
    notebooks = sorted(p for p in ROOT.rglob("*.ipynb") if "artifacts" not in p.relative_to(ROOT).parts and ".ipynb_checkpoints" not in p.parts and not any(x.startswith(".") for x in p.relative_to(ROOT).parts))
    if not notebooks:
        raise RuntimeError("No notebooks found")
    for p in notebooks:
        with tempfile.TemporaryDirectory(prefix="notebook-regression-") as tmp:
            work = Path(tmp)
            for folder in ("Datasets", "Data", "images", "utils", "scripts"):
                if (ROOT / folder).is_dir():
                    shutil.copytree(ROOT / folder, work / folder)
            os.environ["PYTHONPATH"] = os.pathsep.join(str(x) for x in (work, work / "utils"))
            nb = nbformat.read(p, as_version=4)
            NotebookClient(nb, timeout=240, kernel_name="python3", resources={"metadata": {"path": str(work)}}).execute()
            target = out / p.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            nbformat.write(nb, target)
            print(f"PASS {p.relative_to(ROOT)}", flush=True)

if __name__ == "__main__":
    main()
