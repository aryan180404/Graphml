"""Build notebooks/train_on_colab.ipynb from the project's own files.

The notebook writes each file into Colab with a plain, readable cell, so it needs no GitHub
repository and hides nothing. A test checks that the notebook is up to date with the code.
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "train_on_colab.ipynb"
PATTERNS = ("pyproject.toml", "requirements-lock.txt", "src/fraudgraph/**/*.py", "src/fraudgraph/**/*.sql",
            "scripts/run_all.py", "scripts/make_report.py", "scripts/benchmark_latency.py",
            "paper/published_numbers.json")


def project_files() -> list[Path]:
    return sorted({p for pattern in PATTERNS for p in ROOT.glob(pattern)})


SETTINGS = '''#@title 1. Settings
#@markdown The full run probably takes hours. With this on, finished runs are kept in your Google Drive, and
#@markdown running the notebook again carries on where it stopped. Google asks for your permission first.
#@markdown With it off, a lost connection can lose everything.
SAVE_TO_GOOGLE_DRIVE = True  #@param {type:"boolean"}
#@markdown A practice run uses a small made-up graph to check that everything works. Its scores mean nothing.
PRACTICE_RUN = False  #@param {type:"boolean"}

import os, shutil, subprocess
from pathlib import Path

BASE = Path(os.environ.get("FRAUDGRAPH_BASE", "/content"))
if SAVE_TO_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    STORE = Path("/content/drive/MyDrive/fraud-graph-ml-run")
else:
    STORE = BASE / "fraud-graph-ml-run"
PROJECT = BASE / "fraud-graph-ml"
for folder in (PROJECT, STORE):
    folder.mkdir(parents=True, exist_ok=True)
os.environ["PROJECT"], os.environ["STORE"], os.environ["BASE"] = str(PROJECT), str(STORE), str(BASE)
os.chdir(PROJECT)
gpu = shutil.which("nvidia-smi") and subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
print(gpu or "No graphics card. Choose Runtime > Change runtime type > T4 GPU, or this will take many hours.")
if not gpu and not PRACTICE_RUN:
    raise SystemExit("Stopped, so that you can switch on the graphics card first.")'''

INSTALL = '''#@title 3. Install the exact tested versions in their own environment
%%bash
set -e
cd "$BASE"
pip install -q uv
[ -d env ] || uv venv -q --python 3.13 env
uv pip install -q --python env/bin/python -r "$PROJECT/requirements-lock.txt"
uv pip install -q --python env/bin/python --no-deps -e "$PROJECT"
env/bin/python -W ignore -c "import torch, torch_geometric; \
print('torch', torch.__version__, '| graphics card in use:', torch.cuda.is_available())"'''

RUN = '''#@title 4. Download the data, train and evaluate
#@markdown Prints one line for each finished run. If it stops, run this cell again: finished runs are skipped.
source = ["--made-up", str(BASE / "made_up")] if PRACTICE_RUN else ["--data", str(BASE / "elliptic")]
python = str(BASE / "env/bin/python")
process = subprocess.Popen([python, "-u", "-W", "ignore", "scripts/run_all.py", *source, "--out", str(STORE)],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in process.stdout:
    print(line, end="")
if process.wait() != 0:
    raise SystemExit("The run stopped with an error. The message is above.")'''

LATENCY = '''#@title 5. Measure the response time of the chosen model over HTTP
results = STORE / ("results_synthetic" if PRACTICE_RUN else "results")
models = STORE / ("artifacts_synthetic" if PRACTICE_RUN else "artifacts")
environment = {**os.environ, "FRAUDGRAPH_ALLOW_DEMO_MODEL": "1"} if PRACTICE_RUN else dict(os.environ)
done = subprocess.run([python, "-W", "ignore", "scripts/benchmark_latency.py", "--bundle",
                       str(models / "bundle"), "--output", str(results / "latency.json")],
                      env=environment, capture_output=True, text=True)
print(done.stdout[-3000:], done.stderr[-3000:] if done.returncode else "")
if done.returncode:
    raise SystemExit("The response time measurement failed. The training results are safe.")'''

PACK = '''#@title 6. Pack the results
import json
wanted = "synthetic" if PRACTICE_RUN else "real"
for path in (results / "summary.json", models / "bundle" / "bundle.json"):
    assert json.loads(path.read_text())["data_source"] == wanted, path
if not PRACTICE_RUN:
    summary = json.loads((results / "summary.json").read_text())
    tuned = [r for r in summary["rows"] if r["group"] == "tuned"]
    for row in sorted(tuned, key=lambda r: (r["track"], -r["auprc"]["mean"])):
        print(f"{row['track']:6s} {row['model']:24s} F1 {row['f1']['mean']:.3f}   area {row['auprc']['mean']:.3f}")
shutil.make_archive(str(BASE / "fraud_results"), "zip", STORE, results.name)
shutil.make_archive(str(BASE / "fraud_model"), "zip", STORE, models.name)
print("Files:", BASE / "fraud_results.zip", "and", BASE / "fraud_model.zip")
try:
    from google.colab import files
    files.download(str(BASE / "fraud_results.zip"))
    files.download(str(BASE / "fraud_model.zip"))
except ImportError:
    pass'''


def build() -> str:
    cells = [new_markdown_cell(
        "# Train and evaluate fraud-graph-ml on the real Elliptic data\n\n"
        "1. Choose **Runtime > Change runtime type > T4 GPU**.\n"
        "2. Choose **Runtime > Run all**. Allow access to Google Drive when asked, so that a lost connection "
        "does not lose finished work.\n"
        "3. Keep this tab open. The full run probably takes hours. If it stops, choose **Run all** again.\n"
        "4. At the end, two files download. Unpack `fraud_results.zip` in the project folder and "
        "run `python scripts/make_report.py`. Keep `fraud_model.zip` for the scoring service.\n\n"
        "No key or password is needed. The data comes from PyTorch Geometric's public copy, or from Kaggle if "
        "that fails. Its licence is Creative Commons Attribution-NonCommercial-NoDerivatives, so do not "
        "republish the data."),
        new_code_cell(SETTINGS),
        new_markdown_cell("## 2. Project files\n\nEach cell below writes one file of the project.")]
    folders = sorted({p.relative_to(ROOT).parent.as_posix() for p in project_files()} - {"."})
    cells.append(new_code_cell(f"for folder in {folders!r}:\n"
                               "    (PROJECT / folder).mkdir(parents=True, exist_ok=True)"))
    for path in project_files():
        cells.append(new_code_cell(f"%%writefile {path.relative_to(ROOT).as_posix()}\n{path.read_text()}"))
    install = INSTALL.split("\n", 1)
    cells.append(new_markdown_cell("## 3. Install, train, measure and pack"))
    cells.append(new_code_cell(install[1]))
    cells += [new_code_cell(c) for c in (RUN, LATENCY, PACK)]
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i:03d}"
    book = new_notebook(cells=cells, metadata={
        "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}})
    nbformat.validate(book)
    return nbformat.writes(book) + "\n"


if __name__ == "__main__":
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(build())
    print(f"wrote {OUTPUT.relative_to(ROOT)} with {len(project_files())} project files")
