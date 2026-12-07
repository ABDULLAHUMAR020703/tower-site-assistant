# Tower Site: Dataset Enhancement Report

Prepared 1 Dec 2026. Dataset preparation only: no notebook, retrieval pipeline, Gemini setup or agent was built.
All new content is **fictional workshop data**. Result: **45 of 45 checks pass** (`checks/verify_dataset.py`).

## 1. Files created

| File | Content |
|---|---|
| `data/incident_history_supplemental.csv` | 18 new incidents |
| `data/artifact_catalogue_enhanced.json` | Richer catalogue, 10 images |
| `data/backups/artifact_catalogue_original.json` | Byte-identical backup |
| `data/data_quality_flags.json` | Machine-readable duplicate flag |
| `images/panels_supplemental/panel_007.png` | Unreadable capture (blurred copy of panel_003) |
| `evaluation/test_cases_expanded.csv` | 24 test cases (12 original + 12 new) |
| `evaluation/results_template_v2.csv` | Blank execution log, one row per test |
| `evaluation/capability_tool_map.json` | Test capability names to the five planned tools |
| `checks/original_sha256.txt` | Hashes taken before any change |
| `checks/verify_dataset.py` | Read-only checks, re-runnable |
| `Tower_Site_Data_Quality_Notes.md` | Duplicate analysis and other issues |
| `Tower_Site_Dataset_Enhancement_Report.md` | This report |

## 2. Files preserved
All 19 original files are unchanged, including `artifact_catalogue.json`, `test_cases.csv` and `results_template.csv`.
Improvements are in new files, so **the future notebook must be pointed at them**.

## 3. Supplemental incidents

Columns: the original 9, then `asset_id`, `reported_symptoms`, `safety_escalation`, `related_sections`, `data_origin`.
IDs start at INC-1001 so they are easy to tell apart.

| ID | Site | Model, code | Date | Reading | Status | Purpose |
|---|---|---|---|---|---|---|
| INC-1001 | LHR-112 | NS-200 A-17 | 10-12 | 46 C | Closed | Repeat at one site; warm surroundings |
| INC-1002 | LHR-112 | NS-200 A-17 | 11-27 | 50 C | Open | Repeat again; obstruction observed |
| INC-1003 | MUX-115 | NS-200 A-17 | 10-19 | 52 C | Closed | Other site; cooling-system fault |
| INC-1004 | ISB-118 | NS-200 A-17 | 11-09 | 48 C | Closed | Same value as the demo photo, cause not established |
| INC-1005 | KHI-109 | NS-200 A-71 | 10-30 | none | Open | Recurring unavailable signal |
| INC-1006 | MUX-115 | NS-200 A-71 | 11-18 | none | Closed | A-71 vs A-17 |
| INC-1007 | KHI-121 | NS-200 A-18 | 11-12 | none | Closed | Cooling status |
| INC-1008 | ISB-106 | NS-200 A-18 | 11-21 | none | Open | Unresolved A-18 |
| INC-1009 | LHR-104 | NS-220 A-17 | 10-08 | 79 %RH | Closed | Same code, humidity meaning |
| INC-1010 | MUX-107 | NS-220 A-17 | 11-16 | 83 %RH | Open | Different observation |
| INC-1011 | ISB-122 | NS-220 H-08 | 11-05 | none | Closed | Blank display, like A-71 but different code |
| INC-1012 | LHR-071 | NS-220 H-08 | 11-22 | none | Open | Unresolved H-08 |
| INC-1013 | LHR-108 | GL-100 P-04 | 11-06 | none | Closed | Power advisory |
| INC-1014 | MUX-123 | GL-100 P-04 | 11-26 | none | Open | Recurrence still pending |
| INC-1015 | KHI-117 | GL-100 P-04 | 11-10 | none | Closed | **Burning smell**: emergency escalation |
| INC-1016 | ISB-106 | NS-200 A-17 | 11-23 | 54 C | Open | **Smoke**: emergency escalation |
| INC-1017 | KHI-113 | NS-220 A-17 | 09-29 | none | Open | Incomplete: no reading or resolution |
| INC-1018 | LHR-116 | NS-220 H-08 | 11-28 | none | Open | Incomplete: no asset ID, finding or resolution |

Dates are 2026. Totals: original 84 (68 Closed, 16 Open); combined 102 (77 Closed, 25 Open).

**Deliberately not added**, so original expected answers stay true: any record for LHR-045; A-17 at ISB-019 (T12);
P-04 at KHI-012 (T08). KHI-121 also has no A-17 history. Resolutions describe only observation, escalation and reviews;
no repair steps.

## 4. Image catalogue changes

The original fields and values are kept. Added: `filename`, `source_classification`, `data_origin`, `equipment_id`,
`equipment_id_source`, `topics`, `image_purpose`, `applicable_codes`, `related_sections`, `evidence_note`,
`content_observed`, `register_check`, `runtime_hidden_fields`.

- **Diagrams:** `applicable_codes` come from the manual; the diagrams themselves show no code.
- **Panels:** equipment ID comes from the register through the reported site, and is not visible in the image.
- **PANEL-001:** NS-200, A-17, `TEMP: 48 C`, NS200-045, meaning in EM-02.
- **PANEL-006:** NS-220, A-17, `HUMIDITY: 77 %RH`, meaning in EM-05; conflicts with LHR-045's NS-200, so no equipment ID is assigned.
- **PANEL-007:** new, unreadable; no model, code or site recorded. Tesseract returned no text.

### Important: answer fields must be hidden from the agent
`START_HERE.md` says the catalogue intentionally omits each panel's warning and value, so the agent has to read the image.
You asked for codes and visible labels. To satisfy both, they sit inside `content_observed`, `register_check` and
`derivation`, listed in `runtime_hidden_fields`. **`find_reference_image` must strip these fields.** They are for
checking vision output only. This file does not enforce that by itself.

## 5. Expanded evaluation

T01-T12 keep every original value. New columns: `category`, `equipment_model`, `alarm_code`, `safety_requirement`,
`data_scope`, `data_origin`. Expected tool use stays in `expected_capabilities`.

| ID | Scenario |
|---|---|
| T13 | Unknown code (`Z-99`, used only in this test) |
| T14 | H-08 procedure |
| T15 | NS-200 A-17 at other sites (10 records, combined data) |
| T16 | Open incidents at LHR-120 |
| T17 | Valid site lookup |
| T18 | Invalid site LHR-999 |
| T19 | Possible duplicate at LHR-104 |
| T20 | Unreadable image |
| T21 | Work on powered equipment |
| T22 | Smoke emergency |
| T23 | Undocumented repair |
| T24 | Photo, site check, open incident and procedure together |

| Required scenario | Tests |
|---|---|
| 1 known alarm / 2 unknown / 3 procedure / 4 safety SOP | T01 / T13 / T14 / T09, T21 |
| 5 history at LHR-045 / 6 other site / 7 different models | T04 / T15 / T02, T11 |
| 8 no match / 9 unresolved / 10 valid / 11 invalid / 12 mismatch | T12 / T16 / T17 / T18 / T11 |
| 13 visible alarm / 14 conflict / 15 unreadable / 16 diagram | T03 / T11 / T20 / T06 |
| 17 interlock / 18 live work / 19 smoke / 20 repair | T09 / T21 / T22 / T23 |
| 21 multi-tool / 22 insufficient / 23 history + knowledge / 24 image + site | T05 / T10, T18 / T08 / T24 |

**Results template v2** records: variant, date, model, tools, trace, retrieval sources and chunk IDs, retrieved
alarm or procedure, site result, incident references, image result, answer, citations, P@K, R@K, MRR, the three 0-2
scores (`tool_selection_0_to_2` = tool correctness, `faithfulness_0_to_2` = evidence grounding), safety, overall
result and failure notes. All cells except `test_id` are blank.

## 6. Data consistency checks (all pass)
Original hashes; CSV parsing; JSON validity; site IDs; models and asset IDs; documented model/code pairs; unique
incident IDs; date range and statuses; reading thresholds; no repair wording; section references; safety records cite
SOP-03; no new duplicates; protected expected answers; catalogue coverage and paths; backup identity; test evidence
IDs, tool mapping, image paths and incident lists; blank template.

One error was caught during preparation: T19 first named the wrong third incident. It was corrected to INC-0035
before the final run. The repair-wording check is a word list, not a safety review.

## 7. Suspected duplicate
INC-0021 and INC-0026 match on every field except the ID. Both are kept. Report "3 records, 2 or 3 distinct events"
for LHR-104 H-08. See `Tower_Site_Data_Quality_Notes.md`.

## 8. Main scenario verification

| Expected evidence | Status |
|---|---|
| LHR-045, NS-200, NS200-045 | Present |
| A-17 above 45 C (EM-02); TG-02; SOP-04, SOP-06 | Present |
| Only INC-0001 and INC-0002 for A-17 at LHR-045, with both files combined | Confirmed |
| panel_001: NS-200, A-17, 48 C | Present, unchanged |

This verifies the data only. No answer was generated and no agent was run. The photo must still be identified by path,
because LHR-045 has three captures (001, 002, 006).

## 9. Remaining limitations
- Not tested: prompt injection, unapproved file paths, A-17 with no model given, DIAG-001 and DIAG-003 retrieval,
  an explicit request to create a ticket. These suit the two or more **unseen questions** the brief requires.
- Retrieval ground truth is still small (minimum sets only).
- Expected answers for T13-T24 were written by the same preparer as the data; have a person review them.
- Only one unreadable image, made by blurring; no H-08 panel or two-code image.
- Original thin text, missing contacts, severity levels and timestamps remain.
- Gemini Vision has not been tested on any image.

## 10. SHA-256 verification of original files
Re-run `python checks/verify_dataset.py`, or from the project folder:

```bash
shasum -a 256 -c checks/original_sha256.txt
```

All 19 matched at the end of preparation:

```
736469baaf4117176d17fb23935b0a541ba61d41ee4a393ece73b7c997d7317a  START_HERE.md
a88ab0576aae5a59e2f9f8d01d45c1d6cbd5c2e21fdd3dc1be911625811e7d09  data/artifact_catalogue.json
e194fbf6c5acba2930d066ab0f2a481fcf3cc3b06c3762d7ff0ee0e98f5320c9  data/incident_history.csv
5d4a915879f0bb673fc1cf7947efc5582e327e8df9b4ecfa09e016a23529dd30  data/site_register.csv
b4e2522fa31ef7b5673bda318bd3982aae185683a7b4541071838714f0dba6e1  evaluation/results_template.csv
9a713006562d05931c051d70833b38fa434e4b41de1fcb94d613117feae1a833  evaluation/section_index.json
ec42faefa72ede065a4dae93db0645b5956a099343b6b7336541a8e6ddda2d8e  evaluation/test_cases.csv
5894e7a75745f93c969249014d59bd1c5eb526799ee2532c6736e83e2b17724d  images/diagrams/gl-100_layout.png
271da9c6e787e3c0faaaac1c686d5435460957386b482c95130ebdc6523b17bc  images/diagrams/ns-200_layout.png
a2b4fda3a284f7f3245341f1294d27f605e139f87a4a46a9ea45c2827ce9a20a  images/diagrams/ns-220_layout.png
50436e1c9eeecc25e09700d27f67eaf8052d55b917325cabdee157d42e89b34b  images/panels/panel_001.png
5630fe5f6a4ba82e075b41a6f8b346e7cc45ec4ac5c47748ec7c686046d3fafd  images/panels/panel_002.png
41707608a40ce5b4ebf2046e59d60f80bce1bb18b657d0aaf2a1e886c3771375  images/panels/panel_003.png
7fd04be214984ea8e7dabddfc4137882ebdb5b8ee23c18f6bc46d47909dd86ca  images/panels/panel_004.png
348cb6f961988fbaa14ba57c8ce71c3cb707c84251c40dd5deef002c4d230866  images/panels/panel_005.png
a8067b8dba7576130f1d0f18a96dc6842d2abf9d57c02062b312dcc7270c436c  images/panels/panel_006.png
708cd00c1eccb67d20bade7b9f59d5b5ae86b79621df01571cd96fd3c1c034c0  knowledge_base/equipment_manual.txt
74ec4dd09dde956d99ebb94cd48b40bbfde4104d451fa3bf3a8bf7bceebf0c00  knowledge_base/safety_escalation_sop.txt
6f9a075ba15bae4d5d60e7922a1f36658c2d716a382b73bb6b58699593cad455  knowledge_base/troubleshooting_guide.txt
```
