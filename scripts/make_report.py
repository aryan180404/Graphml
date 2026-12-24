"""Fill the result blocks in README.md and docs/ from results/. Refuses made-up data."""
from pathlib import Path

from fraudgraph.report import Report

ready = Report(Path(__file__).resolve().parents[1]).write()
print("Result blocks filled from the real run." if ready
      else "No real run found. The result blocks say 'Not run yet'.")
