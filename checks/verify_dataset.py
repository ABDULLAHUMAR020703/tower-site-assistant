"""Read-only consistency checks. Run from the project folder:  python checks/verify_dataset.py"""
import csv, hashlib, json, re, sys
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
results = []

def check(name, passed, detail=""):
    results.append((name, bool(passed), detail))

def read_csv(rel):
    with (ROOT / rel).open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f, strict=True)
        header = next(reader)
        rows = list(reader)
    assert all(len(r) == len(header) for r in rows), f"{rel}: column count mismatch"
    return header, [dict(zip(header, r)) for r in rows]

# original hashes
lines = (ROOT / "checks/original_sha256.txt").read_text().splitlines()
changed = [p for h, p in (l.split("  ", 1) for l in lines) if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != h]
check(f"All {len(lines)} original files unchanged (SHA-256)", not changed, changed)

# parsing
tables = {}
for rel in ["data/site_register.csv", "data/incident_history.csv", "data/incident_history_supplemental.csv",
            "evaluation/test_cases.csv", "evaluation/test_cases_expanded.csv", "evaluation/results_template_v2.csv"]:
    tables[rel] = read_csv(rel)
check("CSV files parse with consistent columns", True, len(tables))
js = {rel: json.loads((ROOT / rel).read_text()) for rel in ["data/artifact_catalogue.json", "data/artifact_catalogue_enhanced.json",
      "data/backups/artifact_catalogue_original.json", "data/data_quality_flags.json", "evaluation/section_index.json",
      "evaluation/capability_tool_map.json"]}
check("JSON files are valid", True, len(js))

sites = {r["site_id"]: r for r in tables["data/site_register.csv"][1]}
orig_header, orig = tables["data/incident_history.csv"]
sup_header, sup = tables["data/incident_history_supplemental.csv"]
combined = orig + sup
manual = (ROOT / "knowledge_base/equipment_manual.txt").read_text()
allowed = {(m, c) for m, c in re.findall(r"(?m)^EM-0[2-7] \| (NS-200|NS-220|GL-100) ([A-Z]-\d\d):", manual)}

check("Supplemental schema starts with the original 9 columns", sup_header[:9] == orig_header)
check("Supplemental record count is 15-20", 15 <= len(sup) <= 20, len(sup))
check("All site IDs exist in the register", all(r["site_id"] in sites for r in sup))
check("Models match the register", all(r["equipment_model"] == sites[r["site_id"]]["equipment_model"] for r in sup))
check("Asset IDs match the register (blank allowed)", all(r["asset_id"] in ("", sites[r["site_id"]]["asset_id"]) for r in sup),
      [r["incident_id"] for r in sup if not r["asset_id"]])
check("Every model/code pair is documented", len(allowed) == 6 and all((r["equipment_model"], r["warning_code"]) in allowed for r in combined))
ids = Counter(r["incident_id"] for r in combined)
check("Incident IDs unique across both files", max(ids.values()) == 1, len(ids))
check("Dates valid, within 2026-06-01..2026-11-30", all(date(2026, 6, 1) <= date.fromisoformat(r["observed_date"]) <= date(2026, 11, 30) for r in sup))
check("Statuses are Open or Closed", all(r["status"] in ("Open", "Closed") for r in combined))
check("Closed supplemental records have a finding and resolution", all(r["recorded_finding"] and r["resolution_summary"] for r in sup if r["status"] == "Closed"))
check("Provenance marked on every supplemental record", all(r["data_origin"] == "workshop_supplemental" for r in sup))

reading_ok = []
for r in sup:
    value = r["recorded_reading"]
    if not value:
        reading_ok.append(True)
    elif (r["equipment_model"], r["warning_code"]) == ("NS-200", "A-17"):
        reading_ok.append(value.endswith(" C") and int(value.split()[0]) > 45)
    elif (r["equipment_model"], r["warning_code"]) == ("NS-220", "A-17"):
        reading_ok.append(value.endswith(" %RH") and int(value.split()[0]) > 75)
    else:
        reading_ok.append(False)          # other codes must not carry a measurement
check("Readings agree with documented thresholds", all(reading_ok))
repair_words = re.compile(r"\b(replace[d]?|rewire|reset|bypass|tighten|disconnect|reconnect|install)\b", re.I)
check("No repair or intervention wording in supplemental records",
      not any(repair_words.search(r["recorded_finding"] + " " + r["resolution_summary"]) for r in sup))
sections = {s["section_id"] for s in js["evaluation/section_index.json"]}
check("Related sections exist", all(set(r["related_sections"].split(";")) <= sections for r in sup))
check("Safety escalations cite SOP-03", all(("SOP-03" in r["related_sections"]) == (r["safety_escalation"] == "Yes") for r in sup),
      [r["incident_id"] for r in sup if r["safety_escalation"] == "Yes"])

key = lambda r: tuple(r[c] for c in orig_header[1:])
dup_all = [sorted(r["incident_id"] for r in combined if key(r) == k) for k, n in Counter(map(key, combined)).items() if n > 1]
check("Only the known original duplicate (INC-0021, INC-0026)", dup_all == [["INC-0021", "INC-0026"]], dup_all)
event = lambda r: (r["site_id"], r["warning_code"], r["observed_date"])
new_events = Counter(map(event, combined))
check("No supplemental record repeats a site/code/date", all(new_events[event(r)] == 1 for r in sup))

pick = lambda data, **f: sorted(r["incident_id"] for r in data if all(r[k] == v for k, v in f.items()))
check("LHR-045 A-17 is still exactly INC-0001, INC-0002", pick(combined, site_id="LHR-045", warning_code="A-17") == ["INC-0001", "INC-0002"])
check("LHR-045 has no supplemental records", not pick(sup, site_id="LHR-045"))
check("ISB-019 still has no A-17 (T12)", not pick(combined, site_id="ISB-019", warning_code="A-17"))
check("KHI-012 P-04 is still only INC-0005 (T08)", pick(combined, site_id="KHI-012", warning_code="P-04") == ["INC-0005"])
check("KHI-121 offers a second A-17 no-match site", not pick(combined, site_id="KHI-121", warning_code="A-17"))
covered = Counter((r["equipment_model"], r["warning_code"]) for r in sup)
check("Every model/code pair has supplemental records", set(covered) == allowed, dict((f"{m} {c}", n) for (m, c), n in covered.items()))

# catalogue and images
old, new = js["data/artifact_catalogue.json"], js["data/artifact_catalogue_enhanced.json"]
check("Catalogue backup is identical to the original", (ROOT / "data/artifact_catalogue.json").read_bytes() == (ROOT / "data/backups/artifact_catalogue_original.json").read_bytes())
check("Enhanced catalogue keeps every original field and value", all(all(n[k] == v for k, v in o.items()) for o, n in zip(old, new)))
on_disk = {str(p.relative_to(ROOT)) for p in (ROOT / "images").rglob("*.png")}
check("Catalogue covers every PNG and every path exists", {e["file_path"] for e in new} == on_disk and len(new) == len(on_disk), len(on_disk))
check("Artifact IDs unique", len({e["artifact_id"] for e in new}) == len(new))
by = {e["artifact_id"]: e for e in new}
p1, p6 = by["PANEL-001"], by["PANEL-006"]
check("PANEL-001 = NS-200, A-17, 48 C", (p1["content_observed"]["equipment_model"], p1["content_observed"]["alarm_codes"], p1["content_observed"]["reading"], p1["equipment_id"]) == ("NS-200", ["A-17"], "TEMP: 48 C", "NS200-045"))
check("PANEL-006 = NS-220 A-17, flagged against register, no equipment ID", p6["content_observed"]["equipment_model"] == "NS-220" and not p6["register_check"]["model_matches_register"] and p6["equipment_id"] is None)
check("A-17 maps to different sections by model", (p1["content_observed"]["code_meaning_section"], p6["content_observed"]["code_meaning_section"]) == ("EM-02", "EM-05"))

# evaluation
_, old_tests = tables["evaluation/test_cases.csv"]
_, tests = tables["evaluation/test_cases_expanded.csv"]
check("Expanded set has 20-24 unique tests", 20 <= len(tests) <= 24 and len({t["test_id"] for t in tests}) == len(tests), len(tests))
check("Original 12 tests preserved field for field", all(all(n[k] == v for k, v in o.items()) for o, n in zip(old_tests, tests)))
known = sections | set(sites) | set(by) | set(ids)
unknown = {t["test_id"]: [e for e in t["expected_evidence"].split(";") if e not in known] for t in tests}
check("Every expected evidence ID exists", not any(unknown.values()), {k: v for k, v in unknown.items() if v})
tools = js["evaluation/capability_tool_map.json"]
check("Capabilities map to the five planned tools", all(set(t["expected_capabilities"].split(";")) <= set(tools) for t in tests) and len(set(tools.values())) == 5)
check("Test image paths exist", all((ROOT / t["image_path"]).is_file() for t in tests if t["image_path"]))
check("Test site IDs exist (T18 is intentionally invalid)", all(t["site_id"] in sites for t in tests if t["site_id"] and t["test_id"] != "T18") and "LHR-999" not in sites)
ev = {t["test_id"]: {e for e in t["expected_evidence"].split(";") if e.startswith("INC-")} for t in tests}
t15 = {r["incident_id"] for r in combined if r["equipment_model"] == "NS-200" and r["warning_code"] == "A-17" and r["site_id"] != "LHR-045"}
check("T15 incident list matches the data", ev["T15"] == t15, sorted(t15))
check("T16 incident list matches the data", sorted(ev["T16"]) == pick(combined, site_id="LHR-120", status="Open"))
check("T19 incident list matches the data", sorted(ev["T19"]) == pick(combined, site_id="LHR-104", warning_code="H-08"))
check("T24: INC-0006 is the only open ISB-019 record", pick(combined, site_id="ISB-019", status="Open") == ["INC-0006"])
_, template = tables["evaluation/results_template_v2.csv"]
check("Results template is blank except test IDs", [r["test_id"] for r in template] == [t["test_id"] for t in tests] and all(not v for r in template for k, v in r.items() if k != "test_id"))

# main scenario
text = "".join((ROOT / "knowledge_base" / f).read_text() for f in ["equipment_manual.txt", "troubleshooting_guide.txt", "safety_escalation_sop.txt"])
check("Main scenario evidence intact", sites["LHR-045"]["equipment_model"] == "NS-200" and sites["LHR-045"]["asset_id"] == "NS200-045"
      and all(f"{s} |" in text for s in ["EM-02", "TG-02", "SOP-04", "SOP-06"]) and "45 degrees Celsius" in text
      and pick(combined, site_id="LHR-045", warning_code="A-17") == ["INC-0001", "INC-0002"])

for name, passed, detail in results:
    print("PASS" if passed else "FAIL", "|", name, "|", detail if detail != "" else "")
print(f"\n{sum(p for _, p, _ in results)}/{len(results)} checks passed")
sys.exit(0 if all(p for _, p, _ in results) else 1)
