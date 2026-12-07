"""Read-only, filtered search over the original and supplemental incident records."""
import re
from datetime import date

from .data_loader import duplicate_flags, load_incidents, load_sites

LIMIT = 40
SCOPE_NOTE = "Only the supplied synthetic records were searched. Past findings do not explain a new fault."


def search(site_id: str = "", warning_code: str = "", equipment_model: str = "", asset_id: str = "", status: str = "",
           exclude_site_id: str = "", date_from: str = "", date_to: str = "") -> dict:
    filters = {name: (value or "").strip() for name, value in locals().items()}
    for name in ("site_id", "warning_code", "equipment_model", "asset_id", "exclude_site_id"):
        filters[name] = filters[name].upper()
    filters["status"] = filters["status"].capitalize()
    applied = {k: v for k, v in filters.items() if v}
    if not any(filters[k] for k in ("site_id", "warning_code", "equipment_model", "asset_id")):
        return {"error": "Give at least a site ID, warning code, equipment model or equipment ID. Unfiltered access is not allowed."}
    for key in ("site_id", "exclude_site_id"):
        if filters[key] and not re.fullmatch(r"[A-Z]{2,5}-\d{2,5}", filters[key]):
            return {"error": f"Invalid {key}. Use the site ID format of the register."}
    if filters["status"] and filters["status"] not in ("Open", "Closed"):
        return {"error": "status must be Open or Closed."}
    try:
        for key in ("date_from", "date_to"):
            if filters[key]:
                date.fromisoformat(filters[key])
    except ValueError:
        return {"error": "Dates must use YYYY-MM-DD."}

    sites = load_sites()
    if filters["site_id"] and filters["site_id"] not in set(sites.site_id):
        return {"filters": applied, "error": f"{filters['site_id']} is not in the supplied site register.", "records": []}
    data = load_incidents()
    register_asset = dict(zip(sites.site_id, sites.asset_id))
    effective_asset = data.asset_id.where(data.asset_id != "", data.site_id.map(register_asset))
    mask = data.incident_id != ""
    for column, key in (("site_id", "site_id"), ("warning_code", "warning_code"), ("equipment_model", "equipment_model"), ("status", "status")):
        if filters[key]:
            mask &= data[column] == filters[key]
    if filters["asset_id"]:
        mask &= effective_asset == filters["asset_id"]
    if filters["exclude_site_id"]:
        mask &= data.site_id != filters["exclude_site_id"]
    if filters["date_from"]:
        mask &= data.observed_date >= filters["date_from"]
    if filters["date_to"]:
        mask &= data.observed_date <= filters["date_to"]
    found = data[mask].sort_values(["observed_date", "incident_id"])
    if found.empty:
        return {"filters": applied, "total": 0, "records": [],
                "message": "No matching record exists in the supplied dataset (this does not mean it never happened).",
                "note": SCOPE_NOTE}

    records = []
    for index, row in found.iterrows():
        records.append({
            "incident_id": row.incident_id, "site_id": row.site_id, "observed_date": row.observed_date,
            "equipment_model": row.equipment_model, "asset_id": effective_asset[index],
            "asset_id_basis": "incident record" if row.asset_id else "site register (assumes one asset per site)",
            "warning_code": row.warning_code, "recorded_reading": row.recorded_reading or "not recorded",
            "reported_symptoms": row.get("reported_symptoms") or "not recorded",
            "recorded_finding": row.recorded_finding or "not recorded",
            "resolution_summary": row.resolution_summary or "not recorded", "status": row.status,
            "safety_escalation": row.get("safety_escalation") or "not recorded", "record_source": row.record_source})
    ids = set(found.incident_id)
    duplicates, extra = [], 0
    for flag in duplicate_flags():
        present = [i for i in flag["incident_ids"] if i in ids]
        if len(present) > 1:
            duplicates.append({"incident_ids": present, "warning": "Possible duplicate: these may describe one event."})
            extra += len(present) - 1
    total = len(records)
    return {"filters": applied, "total": total,
            "distinct_events": f"{total - extra} to {total}" if extra else str(total),
            "by_status": found.status.value_counts().to_dict(), "by_site": found.site_id.value_counts().to_dict(),
            "possible_duplicates": duplicates, "records": records[-LIMIT:], "truncated": total > LIMIT, "note": SCOPE_NOTE}
