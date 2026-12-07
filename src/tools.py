"""The five read-only agent tools. Each returns JSON; errors are returned as data, never hidden."""
import json

from langchain_core.tools import tool

from . import data_loader, image_analysis, incident_search, knowledge_retrieval, site_lookup

TOOL_NAMES = ["search_knowledge", "analyze_image", "lookup_site", "search_incident_history", "find_reference_image"]


def _run(function, *args, **kwargs) -> str:
    try:
        return json.dumps(function(*args, **kwargs), ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"error": f"{type(exc).__name__}: {str(exc)[:600]}"})


def build_tools(uploads: dict = None, engineer_text: str = "") -> list:
    """Create the tools for ONE investigation. `uploads` holds only the images the engineer attached to it.

    An equipment model counts as confirmed only if the engineer wrote it, the site register returned it or a photograph
    showed it. An unconfirmed model chosen by the language model never narrows a search.
    """
    uploads = dict(uploads or {})
    confirmed = set(data_loader.models_in(engineer_text))

    @tool
    def search_knowledge(query: str, equipment_model: str = "") -> str:
        """Search the approved equipment manual, troubleshooting guide and safety SOP. Returns matching sections with
        section IDs, chunk IDs and source files. Give equipment_model only when it is known.
        Returns evidence only; it does not write the answer."""
        requested = data_loader.models_in(f"{equipment_model} {query}")
        usable = tuple(m for m in requested if m in confirmed)
        ignored = [m for m in requested if m not in confirmed]

        def run():
            found = knowledge_retrieval.search(query, "", models=usable)
            if ignored:
                found["note"] = (f"Model filter not applied for unconfirmed model(s) {ignored}: confirm the model with "
                                 "the engineer, lookup_site or analyze_image.")
            return found

        return _run(run)

    @tool
    def analyze_image(image_id: str, question: str) -> str:
        """Look at one image with Gemini Vision and answer a focused question about what is visible. image_id is the ID of
        an image the engineer attached or an approved catalogue ID or filename (use find_reference_image to discover
        them). File paths are rejected."""
        reply = _run(image_analysis.analyze, image_id, question, uploads)
        confirmed.update(data_loader.models_in(json.loads(reply).get("equipment_model") or ""))
        return reply

    @tool
    def lookup_site(site_id: str) -> str:
        """Read the site register record of ONE site: region, site type, registered equipment model and equipment ID."""
        reply = _run(site_lookup.lookup, site_id)
        confirmed.update(data_loader.models_in(json.loads(reply).get("equipment_model", "")))
        return reply

    @tool
    def search_incident_history(site_id: str = "", warning_code: str = "", equipment_model: str = "", asset_id: str = "",
                                status: str = "", exclude_site_id: str = "", date_from: str = "", date_to: str = "") -> str:
        """Search historical incident records. Give at least one of site_id, warning_code, equipment_model or asset_id.
        status is Open or Closed. Use exclude_site_id to find the same alarm at OTHER sites. Dates are YYYY-MM-DD."""
        unconfirmed = [m for m in data_loader.models_in(equipment_model) if m not in confirmed]
        if unconfirmed:
            return json.dumps({"error": f"equipment_model {unconfirmed[0]} is not confirmed by the engineer, the site "
                                        "register or a photograph. Confirm it first, or search without equipment_model."})
        return _run(incident_search.search, site_id, warning_code, equipment_model, asset_id, status, exclude_site_id,
                    date_from, date_to)

    @tool
    def find_reference_image(query: str = "", equipment_model: str = "", site_id: str = "", category: str = "") -> str:
        """Find approved images by catalogue description (not by looking at them). category is reference_diagram or
        panel_capture. Returns image IDs and descriptions; use analyze_image to see what an image shows."""
        matches = image_analysis.find_reference_images(query, equipment_model, site_id, category)
        return json.dumps({"matches": matches, "note": "Catalogue metadata only. Visual content requires analyze_image."})

    models = ", ".join(data_loader.known_models())
    for item in (search_knowledge, search_incident_history, find_reference_image):
        item.description += f" Equipment models in this dataset: {models}."
    return [search_knowledge, analyze_image, lookup_site, search_incident_history, find_reference_image]
