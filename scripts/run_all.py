"""Run every experiment.

  python scripts/run_all.py --data data/elliptic          real data, full budget
  python scripts/run_all.py --made-up /tmp/fake --out /tmp/out   quick check that the code runs
"""
import argparse
import json
from pathlib import Path

from fraudgraph.data import download_elliptic, load_graph, verify_against_pyg
from fraudgraph.experiments import FULL, QUICK
from fraudgraph.pipeline import Pipeline
from fraudgraph.synthetic import write_synthetic

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
source = parser.add_mutually_exclusive_group(required=True)
source.add_argument("--data", type=Path, help="folder for the Elliptic files; downloaded if missing")
source.add_argument("--made-up", type=Path, help="write a small made-up graph here and use it")
parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1], help="where results go")
args = parser.parse_args()

if args.made_up:
    graph = load_graph(write_synthetic(args.made_up / "raw"))
    Pipeline(graph, args.out, QUICK).run()
    print("The code ran. These scores come from a made-up graph and mean nothing.")
else:
    raw = download_elliptic(args.data)
    graph = load_graph(raw)
    agreement = verify_against_pyg(graph, args.data)
    graph.info["agreement_with_pytorch_geometric"] = agreement
    print("SQL preparation agrees with PyTorch Geometric:", json.dumps(agreement))
    Pipeline(graph, args.out, FULL).run()
