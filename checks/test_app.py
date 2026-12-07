"""Automated Streamlit checks: page load, one real investigation with an uploaded photograph, and reset.

    python checks/test_app.py        (uses the Gemini API)
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
results = []


def check(name, passed):
    results.append(passed)
    print("PASS" if passed else "FAIL", "|", name)


app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
check("page loads without exceptions", not app.exception and not app.error)
check("title shown", app.title[0].value == "Tower Site AI Assistant")
check("sidebar reports Gemini connected", any("Gemini connected" in s.value for s in app.sidebar.success))

if hasattr(app, "file_uploader"):
    photo = (ROOT / "images/panels/panel_004.png").read_bytes()
    app.text_input(key="site_id").set_value("KHI-012")
    app.file_uploader[0].upload("field_photo.png", photo, "image/png")
    app.run()
    app.chat_input[0].set_value("What does the warning in my photo mean here, and has it happened before?").run()
    check("upload investigation runs without exceptions", not app.exception)
    result = app.session_state["history"][-1]["result"]
    seen = [s["result"] for s in result["trace"] if s["tool"] == "analyze_image" and s["ok"]]
    check("uploaded bytes reached Gemini Vision as UPLOAD-1",
          result["image_id"] == "UPLOAD-1" and any(r["image_source"] == "engineer_upload" for r in seen))
    check("vision read the photographed code and model",
          any(r.get("warning_code") == "P-04" and "GL-100" in (r.get("equipment_model") or "") for r in seen))
    check("investigation trace is shown", any("Investigation Trace" in e.label for e in app.expander))
    print("      tools:", result["tools_used"], "| error:", result["error"] or "none")
else:
    print("NOTE | this Streamlit version cannot simulate file uploads; upload one photograph by hand")

app.sidebar.button[0].click().run()
check("New investigation clears the history", app.session_state["history"] == [])
print(f"\n{sum(results)}/{len(results)} app checks passed")
sys.exit(0 if all(results) else 1)
