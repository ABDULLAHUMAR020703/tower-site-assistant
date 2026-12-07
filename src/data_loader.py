"""Read-only loading and validation of the structured files. Problems are reported, never corrected."""
import json
import re
from functools import lru_cache

import pandas as pd

from . import config


def _csv(path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required data file is missing: {path.relative_to(config.ROOT)}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


@lru_cache(maxsize=1)
def _sites():
    return _csv(config.DATA_DIR / "site_register.csv")


def load_sites() -> pd.DataFrame:
    return _sites().copy()


@lru_cache(maxsize=1)
def _incidents():
    original = _csv(config.DATA_DIR / "incident_history.csv").assign(record_source="original")
    extra = _csv(config.DATA_DIR / "incident_history_supplemental.csv").assign(record_source="supplemental")
    return pd.concat([original, extra], ignore_index=True).fillna("")


def load_incidents() -> pd.DataFrame:
    return _incidents().copy()


@lru_cache(maxsize=1)
def duplicate_flags() -> tuple:
    return tuple(json.loads((config.DATA_DIR / "data_quality_flags.json").read_text()))


@lru_cache(maxsize=1)
def _catalogue_text() -> str:
    entries = json.loads((config.DATA_DIR / "artifact_catalogue_enhanced.json").read_text())
    # Evaluation-only answers are removed here, so no runtime module ever receives them.
    for entry in entries:
        for field in entry.get("runtime_hidden_fields", []) + ["runtime_hidden_fields"]:
            entry.pop(field, None)
    return json.dumps(entries)


def load_catalogue() -> list:
    return json.loads(_catalogue_text())


# --------------------------------------------------------------- vocabulary, always derived from the dataset
@lru_cache(maxsize=1)
def known_models() -> tuple:
    models = set(_sites().equipment_model) | {e.get("equipment_model") for e in load_catalogue()}
    return tuple(sorted(m for m in models if m))


@lru_cache(maxsize=1)
def _model_patterns() -> tuple:
    """Each known model, tolerant of a missing or spaced hyphen."""
    patterns = []
    for model in known_models():
        parts = [re.escape(p) for p in re.split(r"[-\s]+", model)]
        patterns.append((model, re.compile(r"(?<![A-Za-z0-9])" + r"[-\s]?".join(parts) + r"(?![0-9])", re.I)))
    return tuple(patterns)


def models_in(text: str) -> list:
    return [model for model, pattern in _model_patterns() if pattern.search(text or "")]


CODE_RE = re.compile(r"\b[A-Z]-\d{2}\b")


def codes_in(text: str) -> list:
    known = set(_incidents().warning_code)
    return sorted(set(CODE_RE.findall(text or "")) | {c for c in known if re.search(rf"\b{re.escape(c)}\b", text or "")})


def documented_codes() -> set:
    """(model, code) pairs named together in a section heading of the knowledge base."""
    pairs = set()
    for path in sorted(config.KB_DIR.glob("*.txt")):
        for heading in re.findall(r"(?m)^[A-Z]{2,4}-\d{2} \| (.+)$", path.read_text(encoding="utf-8")):
            pairs |= {(m, c) for m in models_in(heading) for c in codes_in(heading)}
    return pairs


def validate() -> pd.DataFrame:
    sites, incidents, catalogue = load_sites(), load_incidents(), load_catalogue()
    reg = sites.set_index("site_id")
    known = incidents[incidents.site_id.isin(reg.index)]
    asset = known[known.asset_id != ""]
    pairs = set(zip(incidents.equipment_model, incidents.warning_code))
    duplicate_ids = incidents.incident_id[incidents.incident_id.duplicated()].tolist()
    checks = [
        ("Site IDs unique and well formed", sites.site_id.is_unique and sites.site_id.str.fullmatch(r"[A-Z]{3}-\d{3}").all(), ""),
        ("Equipment IDs unique", sites.asset_id.is_unique, ""),
        ("Incident references unique", not duplicate_ids, duplicate_ids),
        ("Incident site IDs exist", len(known) == len(incidents), sorted(set(incidents.site_id) - set(reg.index))),
        ("Incident models match register", (reg.loc[known.site_id, "equipment_model"].values == known.equipment_model.values).all(), ""),
        ("Incident asset IDs match register (blank allowed)", (reg.loc[asset.site_id, "asset_id"].values == asset.asset_id.values).all(),
         f"{(incidents.asset_id == '').sum()} records have no asset ID"),
        ("Alarm codes documented for the model", pairs <= documented_codes(), sorted(pairs - documented_codes())),
        ("Catalogue image files exist", all((config.ROOT / e["file_path"]).is_file() for e in catalogue), len(catalogue)),
        ("Suspected duplicates (kept and flagged)", True, [f["incident_ids"] for f in duplicate_flags()]),
    ]
    return pd.DataFrame([{"check": n, "passed": bool(p), "detail": str(d)} for n, p, d in checks])
