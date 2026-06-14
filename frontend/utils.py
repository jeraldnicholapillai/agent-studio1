"""
Shared helpers for the Streamlit frontend: a small REST client for the
FastAPI backend, plus a bit of shared CSS for a ChatGPT / Azure AI Studio
style look and feel.
"""
import os
import requests
import streamlit as st

API_BASE_URL = os.environ.get("AGENT_STUDIO_API_URL", "http://localhost:8000")


# ---------------------------------------------------------------------------
# Generic request helper
# ---------------------------------------------------------------------------

def _request(method: str, path: str, **kwargs):
    url = f"{API_BASE_URL}{path}"
    try:
        resp = requests.request(method, url, timeout=120, **kwargs)
    except requests.exceptions.ConnectionError:
        st.error(
            "⚠️ Could not reach the Agent Studio API. "
            f"Make sure the backend is running at {API_BASE_URL}."
        )
        st.stop()

    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:  # noqa: BLE001
            detail = resp.text
        st.error(f"API error ({resp.status_code}): {detail}")
        st.stop()

    if resp.content:
        return resp.json()
    return None


def api_get(path: str):
    return _request("GET", path)


def api_post(path: str, json_data: dict | None = None, files=None):
    if files:
        return _request("POST", path, files=files)
    return _request("POST", path, json=json_data or {})


def api_put(path: str, json_data: dict):
    return _request("PUT", path, json=json_data)


def api_delete(path: str):
    return _request("DELETE", path)


# ---------------------------------------------------------------------------
# Shared page setup / styling
# ---------------------------------------------------------------------------

def setup_page(title: str, icon: str = "🧠"):
    st.set_page_config(page_title=f"Agent Studio · {title}", page_icon=icon, layout="wide")
    st.markdown(
        """
        <style>
        /* Tighten up default Streamlit spacing for a denser, app-like feel */
        .block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 1200px; }

        /* Card styling reminiscent of Azure AI Studio panels */
        .as-card {
            background-color: var(--secondary-background-color);
            border: 1px solid rgba(128,128,128,0.2);
            border-radius: 10px;
            padding: 1.1rem 1.3rem;
            margin-bottom: 0.9rem;
        }
        .as-card h4 { margin-top: 0; }

        /* Chat bubbles, ChatGPT-style */
        .chat-bubble-user {
            background-color: #2f6feb22;
            border-radius: 12px;
            padding: 0.8rem 1rem;
            margin: 0.4rem 0;
        }
        .chat-bubble-assistant {
            background-color: rgba(128,128,128,0.08);
            border-radius: 12px;
            padding: 0.8rem 1rem;
            margin: 0.4rem 0;
        }
        .citation-pill {
            display: inline-block;
            background-color: rgba(47,111,235,0.12);
            color: #2f6feb;
            border-radius: 999px;
            padding: 0.1rem 0.6rem;
            margin: 0.15rem 0.25rem 0.15rem 0;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .status-dot-green { color: #16a34a; font-weight: bold; }
        .status-dot-red { color: #dc2626; font-weight: bold; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title(f"{icon} {title}")


def speak_button(text: str, key: str):
    """
    Renders a small 'play' button that uses the browser's built-in
    speechSynthesis API (Web Speech API) to read `text` aloud.
    Entirely client-side - no audio files, no Azure Speech resource needed.
    """
    import json
    import streamlit.components.v1 as components

    safe_text = json.dumps(text)
    html = f"""
    <div style="display:flex; align-items:center;">
      <button id="speak-{key}" title="Read aloud" style="
          border:none; background:transparent; cursor:pointer;
          font-size:1.1rem; padding:2px 6px; border-radius:6px;">
        🔊
      </button>
      <button id="stop-{key}" title="Stop" style="
          border:none; background:transparent; cursor:pointer;
          font-size:1.1rem; padding:2px 6px; border-radius:6px;">
        ⏹️
      </button>
    </div>
    <script>
      const text_{key} = {safe_text};
      const speakBtn_{key} = document.getElementById("speak-{key}");
      const stopBtn_{key} = document.getElementById("stop-{key}");
      speakBtn_{key}.addEventListener("click", () => {{
        window.speechSynthesis.cancel();
        const utter = new SpeechSynthesisUtterance(text_{key});
        window.speechSynthesis.speak(utter);
      }});
      stopBtn_{key}.addEventListener("click", () => {{
        window.speechSynthesis.cancel();
      }});
    </script>
    """
    components.html(html, height=36)


def render_citations(citations: list[dict]):
    if not citations:
        return
    with st.expander(f"📎 Sources ({len(citations)})", expanded=False):
        for c in citations:
            st.markdown(
                f"<span class='citation-pill'>[{c.get('index', '?')}]</span> "
                f"**{c.get('source', 'unknown')}** — page/slide {c.get('page', '?')}",
                unsafe_allow_html=True,
            )
            st.caption(c.get("text", "")[:400] + ("…" if len(c.get("text", "")) > 400 else ""))
