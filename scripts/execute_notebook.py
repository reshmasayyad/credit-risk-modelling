"""Rerun the project notebook and export a self-contained HTML reading copy."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient
from nbconvert import HTMLExporter
import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/credit_risk_modelling.ipynb"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Override the notebook's default data/raw input")
    args = parser.parse_args()
    if args.input:
        os.environ["STUDY_INPUT"] = str(args.input.resolve())
    document = nbformat.read(NOTEBOOK, as_version=4)
    # Use this environment even if another Python installation supplies a default kernel.
    with TemporaryDirectory() as kernel_dir:
        kernel = Path(kernel_dir) / "python3"
        kernel.mkdir()
        (kernel / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Python 3",
            "language": "python",
        }), encoding="utf-8")
        specs = KernelSpecManager(kernel_dirs=[kernel_dir], ensure_native_kernel=False)
        manager = KernelManager(kernel_name="python3", kernel_spec_manager=specs)
        NotebookClient(document, km=manager, timeout=300).execute(cwd=str(ROOT), cleanup_kc=True)
    nbformat.write(document, NOTEBOOK)
    html, _ = HTMLExporter(template_name="lab").from_notebook_node(document)
    NOTEBOOK.with_suffix(".html").write_text(html, encoding="utf-8")
    print(f"Executed and exported {NOTEBOOK.name}")


if __name__ == "__main__":
    main()
