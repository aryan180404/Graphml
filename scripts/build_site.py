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
             for t in ("safe", "paper") for m in MODELS}
    if any(run["data_source"] != "real" for run in seed0.values()):
        raise ValueError("the page may only show real results")

    served = seed0["safe", "forest_plus_crossfit"]
    alarm = [{"ratio": int(float(r)), **{k: c[k] for k in ("tp", "fp", "fn")}} for r, c in served["cost"].items()]
    main = next(a for a in alarm if a["ratio"] == C.COST_MISSED_ILLICIT)
    n_test = data["summary"]["n_labelled_test"]
    pairs = [(p, ours) for p, ours, _, counted in report._pairs() if counted]
    forest = next((p, o) for p, o in pairs if (p["model"], p["features"]) == ("random_forest", "AF"))
    local = area["safe_random_forest_SAFE_LOCAL_nolinks"]
    comparison = data["comparison"]["tracks"]["safe"]
    latency = report.latency
    text = {
        "font": base64.b64encode((SITE / "overpass.woff2").read_bytes()).decode(),
        "nodes": f"{data['data_profile']['checks']['n_nodes']:,}",
        "gain_facts": f"{area['safe_random_forest'] - local:.3f}",
        "gain_score": f"{area['safe_forest_plus_crossfit'] - area['safe_random_forest']:.3f}",
        "led": comparison["steps_led_by_chosen"], "steps": comparison["steps_compared"],
        "random": f"{data['summary']['illicit_share_of_labelled_test']:.3f}",
        "flagged": len(C.FUTURE_COLUMNS), "columns": C.N_FEATURES, "trials": len(data["tuning"]["trials"]),
        "median": round(latency["sequential"]["median_ms"] + 0.5),
        "rf_paper": f"{area['paper_random_forest']:.3f}", "rf_safe": f"{area['safe_random_forest']:.3f}",
        "sage_on": f"{area['safe_sage_SAFE_links']:.3f}", "sage_off": f"{area['safe_sage_SAFE_nolinks']:.3f}",
        "alert_share": f"{(main['tp'] + main['fp']) / n_test:.0%}",
        "matched": sum(abs(o["f1"]["mean"] - p["f1"]) <= CLOSE for p, o in pairs), "rows": len(pairs),
        "rf_ours": f"{forest[1]['f1']['mean']:.2f}", "rf_theirs": f"{forest[0]['f1']:.2f}",
    }
    payload = {
        "n_test": n_test, "alarm": alarm,
        "ride": {t: {m: [[p["time_step"], p["tp"], p["fp"], p["fn"]] for p in seed0[t, m]["per_step"]]
                     for m in MODELS} for t in ("safe", "paper")},
        "bars": [
            {"name": "The payment alone", "v": round(local, 3), "c": "#9db8ee",
             "t": "Random Forest sees only facts about the payment itself."},
            {"name": "Plus facts about its payers", "v": round(area["safe_random_forest"], 3), "c": "#0a4fd6",
             "t": "The same model also sees summaries of the payments that funded it."},
            {"name": "Plus a graph network's score", "v": round(area["safe_forest_plus_crossfit"], 3), "c": "#007f73",
             "t": "The network adds its opinion as one extra column. This is the model that is served."},
            {"name": "The graph network on its own", "v": round(area["safe_sage"], 3), "c": "#d4006a",
             "t": "GraphSAGE reads the links directly, with no Random Forest. It falls behind."}],
        "examples": json.loads((SITE / "examples.json").read_text()),
        "latency": {"median": round(latency["sequential"]["median_ms"]), "p95": round(latency["sequential"]["p95_ms"]),
                    "payments": latency["request"]["payments"], "where": "a Google Colab computer"},
        "compare": [
            ["Future information", "Used every column. Elliptic now says that this inflated the scores.",
             "Reports the old way for comparison, and an honest version without those columns."],
            ["Direction of money", "Not stated.",
             "In the honest version, messages only travel from earlier payments to later ones."],
            ["Tuning", "Does not mention a separate validation period.",
             "Tuned on periods 30 to 34. A test scrambles all later data and checks that no choice changes."],
            ["Luck", "Does not say how many runs were made.", "Five runs of every model, with the spread reported."],
            ["Graph plus forest", "Gives the network's inner description of each payment to the forest.",
             "Also tries a score from a network that never saw that payment's label, so the forest learns how far "
             "to trust it."],
            ["Proof that links matter", "Compares sets of columns.",
             "Also trains each tested network with its links removed, tuned separately."],
            ["Alert level", "Not stated.",
             "Chosen from the cost of missed fraud, and reported even though it failed."]],
    }
    page = (SITE / "template.html").read_text()
    page = re.sub(r"\{\{(\w+)\}\}", lambda m: str(text[m[1]]), page)
    return page.replace("/*DATA*/null", json.dumps(payload))


if __name__ == "__main__":
    (PUBLIC / "index.html").write_text(build())
    print("wrote public/index.html")
