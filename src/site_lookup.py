"""Read-only lookup of one site in the register."""
import re

from .data_loader import load_sites


def lookup(site_id: str) -> dict:
    site_id = (site_id or "").strip().upper()
    if not site_id:
        return {"found": False, "error": "No site ID was given."}
    sites = load_sites()
    if not re.fullmatch(r"[A-Z]{2,5}-\d{2,5}", site_id):
        return {"found": False, "site_id": site_id[:20],
                "error": f"Invalid site ID format. Use the register format, for example {sites.site_id.iloc[0]}."}
    row = sites[sites.site_id == site_id]
    if row.empty:
        return {"found": False, "site_id": site_id, "error": f"{site_id} is not in the supplied site register."}
    return {"found": True, **row.iloc[0].to_dict(), "source": "data/site_register.csv",
            "note": "The register records the installation; it does not show current equipment condition."}
