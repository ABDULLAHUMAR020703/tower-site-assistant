# Tower Site: Data Quality Notes

All data is fictional. Original files are not corrected; issues are recorded here.

## DQ-001: possible duplicate, INC-0021 and INC-0026

| Field | INC-0021 | INC-0026 | Match? |
|---|---|---|---|
| incident_id | INC-0021 | INC-0026 | **No** |
| site_id | LHR-104 | LHR-104 | Yes |
| equipment_model | NS-220 | NS-220 | Yes |
| warning_code | H-08 | H-08 | Yes |
| observed_date | 2026-08-27 | 2026-08-27 | Yes |
| recorded_reading | (blank) | (blank) | Yes (both missing) |
| recorded_finding | Humidity signal unavailable. | same | Yes |
| resolution_summary | Authorized specialist review completed. | same | Yes |
| status | Closed | Closed | Yes |

**Why they look like duplicates:** every field except the ID matches.

**Why it is not confirmed:** there is no time of day, ticket source or asset ID, and the text is the generic wording used
by many records. Two real events on one day cannot be ruled out.

**How the agent should handle it** (also in `data/data_quality_flags.json`):
- Keep and cite both IDs.
- Say they may describe one event.
- Count as a range. LHR-104 H-08 has **3 records** (INC-0021, INC-0026, INC-0035), meaning **2 or 3 distinct events**.
- Never merge or delete them. The same applies to totals by code, site or status.
- The history tool should attach this flag to its results, so the agent does not have to detect it.

## Other observations (no change made)

| Observation | Effect | Suggested handling |
|---|---|---|
| 81 of 84 original readings are blank | Few values to compare | Report "not recorded"; never infer |
| 63 original resolutions use one generic sentence | Weak resolution search | Quote as recorded |
| Open incidents are sometimes followed by later Closed ones at the same site and code | A later closure may look like it closed the earlier case | Report each status separately (SOP-09) |
| ID order is not date order | "Latest" by ID is wrong | Sort by `observed_date` |
| No asset ID in original incidents | "Same equipment" relies on one asset per site | State the assumption |
| PANEL-006 (NS-220) is reported for LHR-045 (registered NS-200) | Intentional conflict | Flag and request verification (TG-08) |
| Panel captures have no timestamp | Recency unknown | Never call a reading current |
| INC-1017 and INC-1018 are deliberately incomplete | Tests missing-information behaviour | State what is missing |
