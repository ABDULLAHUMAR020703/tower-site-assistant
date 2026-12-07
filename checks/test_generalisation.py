"""Offline proof that the backend follows the data: add a NEW fictional model, site and warning to a temporary copy
of the project and check that loading, retrieval metadata, lookups and tool guards pick them up. No API calls.

    python checks/test_generalisation.py
"""
import csv, json, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PROBE = r'''
import json
from src import data_loader as d, knowledge_retrieval as k, site_lookup, incident_search, agent
from src.tools import build_tools
assert "ZX-900" in d.known_models(), "new model not discovered"
assert d.models_in("the zx 900 unit") == ["ZX-900"]
assert ("ZX-900", "Q-11") in d.documented_codes()
chunk = k.section("EM-10")
assert chunk.metadata["title_models"] == ["ZX-900"] and "Q-11" in chunk.metadata["alarm_codes"]
assert site_lookup.lookup("PEW-501")["equipment_model"] == "ZX-900"
found = incident_search.search(site_id="PEW-501", warning_code="Q-11")
assert [r["incident_id"] for r in found["records"]] == ["INC-9001"]
assert agent.sites_mentioned("problem at pew-501") == ["PEW-501"]
tools = {t.name: t for t in build_tools(engineer_text="ZX-900")}
assert "ZX-900" in tools["search_knowledge"].description
assert json.loads(tools["search_incident_history"].invoke({"equipment_model": "ZX-900"}))["total"] == 1
assert d.validate().passed.all(), d.validate().to_string()
print("PASS: new model, site, warning, section and incident were handled without any code change")
'''

with tempfile.TemporaryDirectory() as folder:
    copy = Path(folder)
    for name in ("src", "data", "knowledge_base", "images"):
        shutil.copytree(ROOT / name, copy / name, ignore=shutil.ignore_patterns("__pycache__"))
    with (copy / "data/site_register.csv").open("a") as f:
        f.write("PEW-501,Peshawar,ZX-900,ZX900-501,Ground\n")
    path = copy / "data/incident_history_supplemental.csv"
    header = next(csv.reader(path.open()))
    row = dict.fromkeys(header, "")
    row.update(incident_id="INC-9001", site_id="PEW-501", equipment_model="ZX-900", warning_code="Q-11",
               observed_date="2026-11-30", status="Open", asset_id="ZX900-501", data_origin="test_only")
    with path.open("a", newline="") as f:
        csv.DictWriter(f, header, lineterminator="\n").writerow(row)
    with (copy / "knowledge_base/equipment_manual.txt").open("a") as f:
        f.write("\nEM-10 | ZX-900 Q-11: test-only advisory\nA fictional section used only by this test.\n")
    run = subprocess.run([sys.executable, "-B", "-c", PROBE], cwd=copy, capture_output=True, text=True)
    print(run.stdout.strip() or run.stderr[-1500:])
    sys.exit(run.returncode)
