"""StudyMate - Beginner level: an AI-powered student utility app (Streamlit).

Run:  streamlit run app.py
"""
from __future__ import annotations

import time

import streamlit as st
from dotenv import load_dotenv

load_dotenv()  # reads .env before the client reads its settings

import prompts  # noqa: E402
import tools  # noqa: E402
from llm_client import LLMClient, LLMError  # noqa: E402
from validators import ValidationError  # noqa: E402

st.set_page_config(page_title="StudyMate", page_icon="📚", layout="centered")

SAMPLE_NOTES = (
    "Photosynthesis is the process by which green plants make glucose from carbon dioxide and water "
    "using light energy. It happens in chloroplasts. The light-dependent reactions occur in the thylakoid "
    "membranes and produce ATP, NADPH and oxygen. The Calvin cycle occurs in the stroma and uses ATP and "
    "NADPH to fix carbon dioxide into glucose. Chlorophyll a absorbs mostly red and blue light and reflects "
    "green light, which is why leaves look green. Light intensity, carbon dioxide concentration and "
    "temperature are the main limiting factors of the rate of photosynthesis."
)
TOOLS = ["Summarise notes", "Quiz from notes", "Improve my answer", "Explain a concept"]


@st.cache_resource
def get_client() -> LLMClient:
    return LLMClient()


client = get_client()


# ----------------------------------------------------------------- helpers
def run_safely(key: str, action) -> None:
    """Run ``action`` and store its result; turn every failure into a friendly message."""
    key = f"out_{key}"  # keep result keys separate from widget / form keys
    st.session_state.pop(key, None)
    try:
        started = time.perf_counter()
        with st.spinner("Working on it..."):
            result = action()
        st.session_state["run_counter"] = st.session_state.get("run_counter", 0) + 1
        st.session_state[key] = {"result": result, "seconds": time.perf_counter() - started,
                                 "id": st.session_state["run_counter"]}
    except ValidationError as exc:           # bad input: nothing was sent to the model
        st.warning(str(exc))
    except LLMError as exc:                  # API problem: input is kept, user can retry
        st.error(f"{exc}\n\nYour input is still in the box - press the button again to retry.")


def show_text_result(key: str, filename: str) -> None:
    saved = st.session_state.get(f"out_{key}")
    if not saved:
        return
    st.divider()
    st.markdown(saved["result"])
    words = len(saved["result"].split())
    st.caption(f"{words} words - generated in {saved['seconds']:.1f}s")
    st.download_button("Download as Markdown", saved["result"], file_name=filename, mime="text/markdown")


def show_quiz(key: str) -> None:
    saved = st.session_state.get(f"out_{key}")
    if not saved:
        return
    quiz, quiz_id = saved["result"], saved["id"]
    st.divider()
    if not quiz:
        st.info("The notes didn't give enough material for questions. Try longer notes.")
        return
    for i, q in enumerate(quiz):
        st.markdown(f"**Q{i + 1}. {q['question']}**")
        st.radio("Your answer", q["options"], index=None, key=f"quiz{quiz_id}-{i}",
                 label_visibility="collapsed")
    if st.button("Check my answers", key=f"quiz{quiz_id}-check"):
        score = 0
        for i, q in enumerate(quiz):
            picked = st.session_state.get(f"quiz{quiz_id}-{i}")
            correct = q["options"][q["answer_index"]]
            if picked == correct:
                score += 1
                st.success(f"Q{i + 1}: correct. {q['explanation']}")
            elif picked is None:
                st.warning(f"Q{i + 1}: not answered. The answer is **{correct}**. {q['explanation']}")
            else:
                st.error(f"Q{i + 1}: not quite. The answer is **{correct}**. {q['explanation']}")
        st.subheader(f"Score: {score} / {len(quiz)}")


# Streamlit forgets a box's text as soon as the box is not on screen, so switching tool would lose the
# notes. We keep a copy in session_state["saved"]; both notes tools share the same "notes" entry.
def restore(widget_key: str, name: str) -> str:
    """Call before creating a widget: refills it from the saved copy. Returns the widget key."""
    st.session_state.setdefault(widget_key, st.session_state.setdefault("saved", {}).get(name, ""))
    return widget_key


def remember(name: str, value: str) -> None:
    st.session_state["saved"][name] = value


def load_sample_notes() -> None:
    st.session_state.setdefault("saved", {})["notes"] = SAMPLE_NOTES
    for widget_key in ("notes_summary", "notes_quiz"):
        st.session_state.pop(widget_key, None)      # so restore() fills the box with the sample


# ----------------------------------------------------------------- layout
st.title("StudyMate")
st.caption("Turn your notes into summaries, quizzes, stronger answers and clear explanations.")

with st.sidebar:
    tool = st.radio("What do you need?", TOOLS)
    st.divider()
    st.caption(f"Model: {client.label}")
    if client.is_mock:
        st.warning("Demo mode: answers come from simple rules, not AI. "
                   "Add LLM_API_KEY to your .env file for real output.")
    with st.expander("Sample notes to try"):
        st.code(SAMPLE_NOTES, language=None, wrap_lines=True)
        if tool in TOOLS[:2]:
            st.button("Use these notes", on_click=load_sample_notes)

if tool == "Summarise notes":
    with st.form("summarise"):
        notes = st.text_area("Your notes", height=220, placeholder="Paste lecture notes or a textbook section...",
                             key=restore("notes_summary", "notes"))
        c1, c2 = st.columns(2)
        style = c1.selectbox("Format", list(prompts.STYLES))
        length = c2.selectbox("Length", list(prompts.LENGTHS), index=1)
        go = st.form_submit_button("Summarise", type="primary")
    remember("notes", notes)
    if go:
        run_safely("summary", lambda: tools.summarise(client, notes, style, length))
    show_text_result("summary", "summary.md")

elif tool == "Quiz from notes":
    with st.form("quiz"):
        notes = st.text_area("Your notes", height=220, placeholder="Paste the notes you want to be quizzed on...",
                             key=restore("notes_quiz", "notes"))
        c1, c2 = st.columns(2)
        n = c1.slider("Number of questions", 1, 10, 5)
        difficulty = c2.selectbox("Difficulty", prompts.DIFFICULTIES, index=1)
        go = st.form_submit_button("Create quiz", type="primary")
    remember("notes", notes)
    if go:
        run_safely("quiz", lambda: tools.generate_quiz(client, notes, n, difficulty))
    show_quiz("quiz")

elif tool == "Improve my answer":
    with st.form("improve"):
        question = st.text_input("Exam question", placeholder="e.g. Explain why leaves appear green.",
                                 key=restore("improve_question", "question"))
        answer = st.text_area("Your answer", height=180, placeholder="Write your answer as you would in the exam...",
                              key=restore("improve_answer", "answer"))
        go = st.form_submit_button("Improve answer", type="primary")
    remember("question", question)
    remember("answer", answer)
    if go:
        run_safely("improved", lambda: tools.improve_answer(client, question, answer))
    show_text_result("improved", "improved_answer.md")

else:
    with st.form("explain"):
        topic = st.text_input("Concept or topic", placeholder="e.g. Gradient descent",
                              key=restore("explain_topic", "topic"))
        level = st.selectbox("Explain it for", list(prompts.LEVELS))
        context = st.text_area("Anything that confuses you? (optional)", height=90,
                               key=restore("explain_context", "context"))
        go = st.form_submit_button("Explain", type="primary")
    remember("topic", topic)
    remember("context", context)
    if go:
        run_safely("explained", lambda: tools.explain_concept(client, topic, level, context))
    show_text_result("explained", "explanation.md")
