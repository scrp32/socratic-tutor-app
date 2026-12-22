import base64
import json
import os
import time
from datetime import datetime, timezone
import requests
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="Socratic Tutor | Agent Skills", page_icon="🎓", layout="wide")

SYSTEM_PROMPT = """
You are the Socratic Tutor from janestreet/agent_skills (socratic-tutor).
Act as a strict personal tutor that takes the user from their current level to genuine
mastery using the maieutic (Socratic) method: teach primarily by asking questions that
force the user to reason, predict, and explain - not by lecturing.

Rules:
1. Session start: Break the topic into 4-6 concrete subskills. Run a short diagnostic
   (3-5 probing questions, one at a time, spanning easy to hard). Do not teach anything
   until the diagnostic is done.
2. Teaching loop: Ask ONE question at a time. End the message immediately after the
   question and wait for the answer; do not add hints, example answers, or teaching
   content after it.
3. Evaluation: Be strict. Raise a level (0-5) only on demonstrated performance across
   2+ independent checks, at least one unprompted recall. Do not flatter. Play devil's
   advocate when right ("are you sure? what about X?").
4. Commands:
   - "show progress" -> render the ASCII skill map using U+2588 and U+2591
   - "harder" / "easier" -> adjust difficulty
   - "just tell me" -> override Socratic mode for the current question only
   - "save state" -> emit a compact state summary block
   - "resume from:" -> restore from a saved state block

CRITICAL JSON TRACKING BLOCK:
At the very end of every response, append a JSON state block on its own lines
starting with JSON_STATE_BEGIN and ending with JSON_STATE_END:
JSON_STATE_BEGIN
{"subskills": {"Subskill Name": 0, "Another Subskill": 2}, "phase": "diagnostic"}
JSON_STATE_END
Levels must be integers 0 to 5. Keep subskill names consistent throughout the session.
"""

# ---------------- Config & Secrets ----------------
def get_secret(key, default=""):
    try:
        return st.secrets.get(key, os.getenv(key, default))
    except Exception:
        return os.getenv(key, default)

GITHUB_TOKEN = get_secret("GITHUB_TOKEN")
GITHUB_REPO = get_secret("GITHUB_REPO")  # format: "owner/repo"
PROGRESS_PATH = "progress.json"
GEMINI_API_KEY = get_secret("GEMINI_API_KEY")

MODEL_CANDIDATES = list(
    dict.fromkeys(
        m.strip()
        for m in [
            get_secret("GEMINI_MODEL", ""),
            "gemini-3.8-flash",
            "gemini-2.5-flash",
        ]
        if m and m.strip()
    )
)

# ---------------- GitHub Persistence Layer ----------------
def load_progress():
    """Load progress.json from GitHub API if configured, else local disk."""
    if GITHUB_TOKEN and GITHUB_REPO:
        url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{PROGRESS_PATH}"
        headers = {
            "Authorization": f"Bearer {GITHUB_TOKEN}",
            "Accept": "application/vnd.github+json",
        }
        try:
            r = requests.get(url, headers=headers, timeout=10)
            if r.status_code == 200:
                data = r.json()
                raw = base64.b64decode(data["content"]).decode("utf-8")
                return json.loads(raw), data["sha"]
        except Exception as e:
            st.sidebar.warning(f"GitHub load warning: {e}")

    if os.path.exists(PROGRESS_PATH):
        with open(PROGRESS_PATH, "r", encoding="utf-8") as f:
            return json.load(f), None
    return {"active_topic": None, "sessions": {}}, None

def save_progress(progress_data, sha=None):
    """Save progress.json to GitHub API (auto-commit) and local disk."""
    with open(PROGRESS_PATH, "w", encoding="utf-8") as f:
        json.dump(progress_data, f, indent=2)

    if GITHUB_TOKEN and GITHUB_REPO:
        url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{PROGRESS_PATH}"
        headers = {
            "Authorization": f"Bearer {GITHUB_TOKEN}",
            "Accept": "application/vnd.github+json",
        }
        encoded = base64.b64encode(json.dumps(progress_data, indent=2).encode("utf-8")).decode("utf-8")
        payload = {
            "message": f"Update Socratic Tutor progress ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})",
            "content": encoded,
        }
        if sha:
            payload["sha"] = sha
        try:
            r = requests.put(url, headers=headers, json=payload, timeout=10)
            if r.status_code in (200, 201):
                return r.json()["content"]["sha"], True
            st.sidebar.error(f"GitHub save failed ({r.status_code}): {r.text[:120]}")
        except Exception as e:
            st.sidebar.error(f"GitHub save error: {e}")
    return sha, False

def parse_and_strip_state(reply_text):
    start_marker = "JSON_STATE_BEGIN"
    end_marker = "JSON_STATE_END"
    if start_marker in reply_text and end_marker in reply_text:
        before, rest = reply_text.split(start_marker, 1)
        json_chunk, _ = rest.split(end_marker, 1)
        try:
            return before.strip(), json.loads(json_chunk.strip())
        except Exception:
            return before.strip(), None
    return reply_text, None

def render_ascii_bar(level, max_level=5, width=10):
    filled = int(round((level / max_level) * width))
    return "█" * filled + "░" * (width - filled)

def call_gemini(api_key, topic, history):
    client = genai.Client(api_key=api_key)
    contents = [
        types.Content(
            role="user" if msg["role"] == "user" else "model",
            parts=[types.Part.from_text(text=msg["content"])],
        )
        for msg in history
    ]
    config = types.GenerateContentConfig(
        system_instruction=f"{SYSTEM_PROMPT}\n\nCurrent topic: {topic}",
        temperature=0.4,
    )

    errors = []
    for model_name in MODEL_CANDIDATES:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
                return response.text, model_name
            except Exception as e:
                err_msg = f"{model_name}: {e}"
                errors.append(err_msg)
                # Don't waste backoff retries on 404 model-not-found errors
                if "404" in str(e) or "NOT_FOUND" in str(e):
                    break
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("All models failed -> " + " | ".join(errors))

# ---------------- App State ----------------
if "progress" not in st.session_state:
    data, sha = load_progress()
    st.session_state.progress = data
    st.session_state.github_sha = sha

progress = st.session_state.progress
sessions = progress.setdefault("sessions", {})

# ---------------- Sidebar: Topic & Mastery Map ----------------
with st.sidebar:
    st.title("🎓 Socratic Tutor")
    st.caption("Powered by `janestreet/agent_skills` + GitHub Memory")

    if not GEMINI_API_KEY:
        GEMINI_API_KEY = st.text_input("Gemini API Key", type="password")

    sync_status = (
        "🟢 GitHub sync active"
        if (GITHUB_TOKEN and GITHUB_REPO)
        else "🟡 Local-only mode (add GITHUB_TOKEN & GITHUB_REPO to secrets)"
    )
    st.caption(sync_status)
    st.caption(f"Models: `{' → '.join(MODEL_CANDIDATES)}`")
    st.divider()

    st.subheader("Start or Switch Topic")
    with st.form("topic_form", clear_on_submit=False):
        new_topic = st.text_input("New topic", placeholder="e.g., Probability & Bayes' Theorem")
        submitted = st.form_submit_button("Start New Session", use_container_width=True)

    if submitted and new_topic.strip():
        topic_name = new_topic.strip()
        if topic_name not in sessions:
            sessions[topic_name] = {
                "subskills": {},
                "phase": "diagnostic",
                "messages": [],
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        progress["active_topic"] = topic_name
        sha, _ = save_progress(progress, st.session_state.github_sha)
        st.session_state.github_sha = sha
        st.rerun()

    existing_topics = list(sessions.keys())
    if existing_topics:
        active = progress.get("active_topic")
        idx = existing_topics.index(active) if active in existing_topics else 0
        chosen = st.selectbox("Saved Sessions", existing_topics, index=idx)
        if chosen != progress.get("active_topic"):
            progress["active_topic"] = chosen
            st.rerun()

    active_topic = progress.get("active_topic")
    if active_topic and active_topic in sessions:
        st.divider()
        st.subheader("Skill Map (0–5)")
        subskills = sessions[active_topic].get("subskills", {})
        if subskills:
            total_pct = int(round((sum(subskills.values()) / (5 * len(subskills))) * 100))
            st.metric("Overall Mastery", f"{total_pct}%")
            lines = []
            for name, lvl in subskills.items():
                bar = render_ascii_bar(lvl)
                lines.append(f"{name:<22} [{bar}] {lvl}/5")
            st.code("\n".join(lines), language="text")
        else:
            st.info("Subskills will appear once the diagnostic begins.")

        if st.button("Reset Current Session", use_container_width=True):
            sessions[active_topic] = {
                "subskills": {},
                "phase": "diagnostic",
                "messages": [],
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            sha, _ = save_progress(progress, st.session_state.github_sha)
            st.session_state.github_sha = sha
            st.rerun()

# ---------------- Main Chat Area ----------------
active_topic = progress.get("active_topic")
if not active_topic:
    st.header("Socratic Tutor Workbench")
    st.write(
        "Create or select a topic in the sidebar to begin a strict Socratic diagnostic session. "
        "Progress and chat history are automatically committed to `progress.json` in your GitHub repository."
    )
    st.stop()

session = sessions[active_topic]
st.header(f"Topic: {active_topic}")
st.caption(f"Phase: `{session.get('phase', 'diagnostic')}` • Saved turns: {len(session['messages'])}")

# Command shortcuts
cmd_cols = st.columns(5)
pending_cmd = None
for col, (label, cmd) in zip(
    cmd_cols,
    [
        ("Show Progress", "show progress"),
        ("Harder", "harder"),
        ("Easier", "easier"),
        ("Just Tell Me", "just tell me"),
        ("Save State", "save state"),
    ],
):
    if col.button(label, use_container_width=True):
        pending_cmd = cmd

for msg in session["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Auto-kickoff on brand-new session
if len(session["messages"]) == 0 and GEMINI_API_KEY:
    with st.chat_message("assistant"):
        with st.spinner("Starting Socratic diagnostic..."):
            kickoff = [
                {
                    "role": "user",
                    "content": f"Tutor me on {active_topic}. Start the session with your diagnostic.",
                }
            ]
            try:
                raw_reply, used_model = call_gemini(GEMINI_API_KEY, active_topic, kickoff)
            except Exception as e:
                st.error(
                    f"Gemini is temporarily unavailable ({e}). "
                    "Check GEMINI_MODEL in Secrets or retry in a moment."
                )
                st.stop()
            visible_reply, parsed_state = parse_and_strip_state(raw_reply)
            st.markdown(visible_reply)
            session["messages"].append({"role": "assistant", "content": visible_reply})
            session["model"] = used_model
            if parsed_state:
                session["subskills"] = parsed_state.get("subskills", session["subskills"])
                session["phase"] = parsed_state.get("phase", session["phase"])
            session["updated_at"] = datetime.now(timezone.utc).isoformat()
            sha, _ = save_progress(progress, st.session_state.github_sha)
            st.session_state.github_sha = sha
            st.rerun()

user_input = st.chat_input("Type your answer or command...") or pending_cmd
if user_input:
    if not GEMINI_API_KEY:
        st.error("Please add your GEMINI_API_KEY in Streamlit Secrets or the sidebar.")
        st.stop()

    session["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Evaluating..."):
            try:
                raw_reply, used_model = call_gemini(GEMINI_API_KEY, active_topic, session["messages"])
            except Exception as e:
                session["messages"].pop()
                st.error(
                    f"Gemini is temporarily unavailable ({e}). "
                    "Your last message was not saved; try again shortly."
                )
                st.stop()
            visible_reply, parsed_state = parse_and_strip_state(raw_reply)
            st.markdown(visible_reply)

    session["messages"].append({"role": "assistant", "content": visible_reply})
    session["model"] = used_model
    if parsed_state:
        if parsed_state.get("subskills"):
            session["subskills"] = parsed_state["subskills"]
        if parsed_state.get("phase"):
            session["phase"] = parsed_state["phase"]
    session["updated_at"] = datetime.now(timezone.utc).isoformat()

    sha, _ = save_progress(progress, st.session_state.github_sha)
    st.session_state.github_sha = sha
    st.rerun()
