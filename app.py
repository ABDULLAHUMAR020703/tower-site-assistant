"""Tower Site AI Assistant - Streamlit interface. Run with:  streamlit run app.py

The interface contains no agent logic: every question goes through src.agent.investigate(), the same function the
notebook uses, so tool restrictions and safety checks are identical.
"""
import re

import streamlit as st

from src import agent, config, data_loader, image_analysis, knowledge_retrieval

SECTION_TITLES = {   # answer heading -> what the engineer is looking at
    "Alarm identified": "Alarm identified", "What the panel shows": "Visual observations (Gemini Vision)",
    "What the equipment manual says": "Equipment documentation (knowledge base)",
    "Site information": "Site information (site register)", "Previous incidents": "Previous incidents (historical records)",
    "Approved procedure": "Approved procedure", "Safety restrictions": "Safety restrictions",
    "What remains uncertain": "What remains uncertain", "Recommended next step": "Recommended next steps",
    "Evidence and sources": "Evidence and sources"}

st.set_page_config(page_title="Tower Site AI Assistant", page_icon="📡", layout="wide")


@st.cache_resource(show_spinner="Starting the assistant: checking Gemini, loading the index and the reranker...")
def load_backend() -> dict:
    """Runs once per server process. Nothing here is reloaded on later interactions."""
    status = {"models": config.verify_models()}
    status["chunks"] = len(knowledge_retrieval.load_chunks())
    knowledge_retrieval.vectorstore()
    status["reranker"] = knowledge_retrieval.reranker().device
    status["sites"] = len(data_loader.load_sites())
    status["incidents"] = data_loader.load_incidents().record_source.value_counts().to_dict()
    catalogue = data_loader.load_catalogue()
    status["images"] = len(catalogue)
    status["diagrams"] = sum(e["category"] == "reference_diagram" for e in catalogue)
    status["data_problems"] = data_loader.validate().query("not passed").check.tolist()
    return status


try:
    backend, startup_error = load_backend(), ""
except Exception as exc:
    backend, startup_error = None, f"{type(exc).__name__}: {str(exc)[:600]}"

state = st.session_state
state.setdefault("history", [])
state.setdefault("upload_key", 0)

with st.sidebar:
    st.header("📡 Tower Site AI Assistant")
    st.caption("Investigates equipment warnings using approved documents, photographs, the site register and incident history.")
    st.subheader("Status")
    if backend:
        st.success(f"Gemini connected: {backend['models']['llm']}")
        st.markdown(f"- **Knowledge base:** {backend['chunks']} sections indexed\n- **Reranker:** ready ({backend['reranker']})\n"
                    f"- **Site register:** {backend['sites']} sites\n- **Incident history:** {sum(backend['incidents'].values())} "
                    f"records ({backend['incidents'].get('original', 0)} original, {backend['incidents'].get('supplemental', 0)} supplemental)\n"
                    f"- **Catalogue images:** {backend['images']} ({backend['diagrams']} reference diagrams)")
        if backend["data_problems"]:
            st.warning("Data checks failed: " + "; ".join(backend["data_problems"]))
    else:
        st.error("Not connected")
    st.divider()
    st.warning("**Safety:** training software with fictional data. It is read-only and advisory. It cannot contact anyone, "
               "change equipment or confirm a site is safe. In an emergency follow your real site procedures.", icon="⚠️")
    if st.button("🔄 New investigation", use_container_width=True):
        state.history, state.upload_key = [], state.upload_key + 1
        for key in ("site_id", "equipment"):
            state[key] = ""
        st.rerun()

st.title("Tower Site AI Assistant")
st.caption("AI-powered equipment investigation and field support.")
if startup_error:
    st.error(f"The assistant could not start. {startup_error}")
    st.stop()

left, middle, right = st.columns([1, 1, 2])
example = data_loader.load_sites().iloc[0]          # placeholder text only, taken from the register
site_id = left.text_input("Site ID", key="site_id", placeholder=f"e.g. {example.site_id}")
equipment = middle.text_input("Equipment ID or model (if known)", key="equipment",
                              placeholder=f"e.g. {example.equipment_model} or {example.asset_id}")
photo = right.file_uploader("Panel photograph (optional, PNG or JPEG, max 5 MB)", type=["png", "jpg", "jpeg"],
                            key=f"photo_{state.upload_key}")
if photo is not None:
    try:
        image_analysis.validate_upload(photo.getvalue())
        right.image(photo.getvalue(), caption="Attached photograph (sent with your next question)", width=320)
    except image_analysis.ImageAccessError as exc:
        right.error(str(exc))


def split_sections(markdown: str):
    """Split the model answer into (intro, {heading: body})."""
    parts = re.split(r"(?m)^###\s+(.+?)\s*$", markdown)
    return parts[0].strip(), {parts[i].strip(): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


def shown_images(result: dict, upload):
    """Images the agent actually selected or analysed in this turn."""
    found = []
    for step in result["trace"]:
        if step["tool"] == "analyze_image" and step["ok"]:
            found.append(step["result"]["image_id"])
        if step["tool"] == "find_reference_image":
            found += [m["artifact_id"] for m in step["result"].get("matches", []) if m["category"] == "reference_diagram"]
    images = []
    for image_id in dict.fromkeys(found):
        if image_id.startswith("UPLOAD"):
            if upload:
                images.append((f"{image_id} (your photograph)", upload))
        else:
            images.append((image_id, image_analysis.catalogue_image(image_id)[1]))
    return images


def render_trace(result: dict):
    with st.expander(f"🔎 Investigation Trace ({len(result['trace'])} tool calls, {result['seconds']}s)"):
        st.caption(f"Site: {result['site_id'] or '-'} · Equipment: {result['equipment'] or '-'} · Image: {result['image_id'] or '-'}")
        if not result["trace"]:
            st.write("No tool was called.")
        for step in result["trace"]:
            icon = "✅" if step["ok"] else "❌"
            who = f"run by the {step['called_by']}" if step.get("called_by") else f"model turn {step['model_turn']}"
            st.markdown(f"**{step['step']}. {icon} `{step['tool']}`** — {who}")
            st.code(", ".join(f"{k}={v!r}" for k, v in step["arguments"].items()) or "(no arguments)", language=None)
            data = step["result"]
            if not step["ok"]:
                st.error(data.get("error", "failed"))
            elif step["tool"] == "search_knowledge":
                st.dataframe([{k: r[k] for k in ("rank", "section_id", "title", "source_file", "chunk_id", "score_type", "score")}
                              for r in data["results"]], hide_index=True)
            elif step["tool"] == "search_incident_history":
                st.write(data.get("message") or f"{data['total']} record(s); distinct events: {data['distinct_events']}")
                if data.get("records"):
                    st.dataframe(data["records"], hide_index=True)
                for duplicate in data.get("possible_duplicates", []):
                    st.warning(f"{', '.join(duplicate['incident_ids'])}: {duplicate['warning']}")
            else:
                st.json(data, expanded=False)
        for warning in result["warnings"]:
            st.warning(warning)


def render(turn: dict):
    result = turn["result"]
    with st.chat_message("user"):
        st.write(result["question"])
        details = [f"Site {result['site_id']}" if result["site_id"] else "", f"Equipment {result['equipment']}" if result["equipment"] else ""]
        if any(details):
            st.caption(" · ".join(d for d in details if d))
        if turn["upload"]:
            st.image(turn["upload"], caption="Attached photograph", width=300)
    with st.chat_message("assistant"):
        for notice in result["notices"]:          # written by backend code: emergency, restricted work, conflicts
            st.error(notice.replace("> ", ""))
        for warning in result["warnings"]:
            if not warning.startswith("CONFLICT"):
                st.warning(warning)
        if result["error"]:
            st.error(result["error"])
        intro, sections = split_sections(result["model_answer"])
        if intro:
            st.markdown(intro)
        order = list(SECTION_TITLES) + [h for h in sections if h not in SECTION_TITLES]
        if result.get("emergency_override"):
            order = list(sections)                  # the emergency action comes first
        for heading in order:
            if sections.get(heading):
                if heading == "Evidence and sources":
                    continue
                with st.container(border=True):
                    st.markdown(f"##### {SECTION_TITLES.get(heading, heading)}")
                    st.markdown(sections[heading])
        images = shown_images(result, turn["upload"])
        if images:
            st.markdown("##### Images used")
            for column, (caption, data) in zip(st.columns(max(len(images), 2)), images):
                column.image(data, caption=caption)
        sources = result["sources"]
        with st.expander("📚 Evidence and sources"):
            st.markdown(sections.get("Evidence and sources", "_The answer listed no sources._"))
            st.markdown("**Returned by the tools** (computed from the trace)")
            for section_id, info in sources["sections"].items():
                chunk = next((c for c in sources["chunk_ids"] if c.startswith(section_id + "_")), "")
                st.markdown(f"- `{section_id}` {info['title']} — {info['source_file']} · chunk `{chunk}`")
            for label, key in (("Incidents", "incidents"), ("Images", "images"), ("Sites", "sites")):
                if sources[key]:
                    st.markdown(f"- **{label}:** {', '.join(sources[key])}")
        render_trace(result)


for turn in state.history:
    render(turn)
if not state.history:
    st.info("Try: *I'm at this site. The panel shows a warning and I've attached a photo. Explain the warning, check whether it "
            "has happened before and recommend the approved procedure.* You can also ask about any site, warning code or "
            "reference diagram in the dataset.")

question = st.chat_input("Describe what you see or ask a question")
if question:
    upload = photo.getvalue() if photo is not None else None
    previous = [{"question": t["result"]["question"], "answer": t["result"]["model_answer"]} for t in state.history]
    with st.spinner("Investigating: choosing tools and gathering evidence..."):
        result = agent.investigate(question, site_id=site_id, equipment=equipment, upload=upload, history=previous)
    state.history.append({"result": result, "upload": upload if result["image_id"] else None})
    st.rerun()
