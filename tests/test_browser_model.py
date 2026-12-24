"""The model in the browser must give the same scores as the Python code."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "tests" / "data" / "browser_model.json"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_browser_scores_match_python():
    code = """
      const fs = require('fs'), [scorer, file, cases] = process.argv.slice(1);
      const s = require(scorer), b = fs.readFileSync(file);
      const model = s.load(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
      const out = JSON.parse(fs.readFileSync(cases))
        .map(c => s.score(model, c.transactions, c.links).map(r => r.final));
      console.log(JSON.stringify(out));"""
    run = subprocess.run(["node", "-e", code, str(ROOT / "public" / "scorer.js"), str(ROOT / "public" / "model.bin"),
                          str(CASES)], capture_output=True, text=True, check=True)
    cases = json.loads(CASES.read_text())
    browser = np.concatenate([np.array(scores) for scores in json.loads(run.stdout)])
    python = np.concatenate([np.array(case["scores"]) for case in cases])
    assert len(python) > 100 and python.max() - python.min() > 0.3  # the cases are varied
    np.testing.assert_allclose(browser, python, atol=1e-6)
