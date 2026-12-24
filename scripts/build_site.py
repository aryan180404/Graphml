"""Build the project page from its template and the results files. No result is typed by hand."""
import base64
import json
import re
from pathlib import Path

from fraudgraph import config as C
from fraudgraph.report import CLOSE, Report

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
PUBLIC = ROOT / "public"
MODELS = ("random_forest", "sage", "forest_plus_crossfit")


def build() -> str:
    report = Report(ROOT)
    rows, data = report.rows, report.data
    area = {name: row["auprc"]["mean"] for name, row in rows.items()}
    seed0 = {(t, m): json.loads((ROOT / f"results/runs/tuned/{t}_{m}_seed0.json").read_text())
             for t in ("safe",) for m in MODELS}
    if any(run["data_source"] != "real" for run in seed0.values()):
        raise ValueError("the page may only show real results")

    planned = seed0["safe", "forest_plus_crossfit"]["cost"][str(C.COST_MISSED_ILLICIT / C.COST_FALSE_ALARM)]
    pairs = [(p, ours) for p, ours, _, counted in report._pairs() if counted]
    text = {
        "font": base64.b64encode((SITE / "overpass.woff2").read_bytes()).decode(),
        "nodes": f"{data['data_profile']['checks']['n_nodes']:,}",
        "forest": f"{area['safe_random_forest']:.2f}", "hybrid": f"{area['safe_forest_plus_crossfit']:.2f}",
        "random": f"{data['summary']['illicit_share_of_labelled_test']:.2f}",
        "flagged": len(C.FUTURE_COLUMNS), "trials": len(data["tuning"]["trials"]),
        "alert_share": f"{(planned['tp'] + planned['fp']) / data['summary']['n_labelled_test']:.0%}",
        "matched": sum(abs(o["f1"]["mean"] - p["f1"]) <= CLOSE for p, o in pairs), "rows": len(pairs),
    }
    payload = {
        "ride": {m: [[p["time_step"], p["tp"], p["fp"], p["fn"]] for p in seed0["safe", m]["per_step"]]
                 for m in MODELS},
        "bars": [{"name": name, "v": round(area[run], 4), "c": colour} for name, run, colour in (
            ("Payment alone", "safe_random_forest_SAFE_LOCAL_nolinks", "#9db8ee"),
            ("+ who paid it", "safe_random_forest", "#0a4fd6"),
            ("+ graph network", "safe_forest_plus_crossfit", "#007f73"),
            ("Graph network without Random Forest", "safe_sage", "#d4006a"))],
        "examples": {k: v for k, v in json.loads((SITE / "examples.json").read_text()).items()
                     if k in ("ordinary", "borderline", "suspicious")},
    }
    page = (SITE / "template.html").read_text()
    page = re.sub(r"\{\{(\w+)\}\}", lambda m: str(text[m[1]]), page)
    return page.replace("/*DATA*/null", json.dumps(payload))


if __name__ == "__main__":
    (PUBLIC / "index.html").write_text(build())
    print("wrote public/index.html")
