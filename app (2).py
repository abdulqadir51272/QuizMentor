"""
QuizMentor - AI study coach (Streamlit + Groq)

Paste notes -> get a quiz -> get graded -> see weak topics ->
take an ADAPTIVE RETEST on only the weak topics -> watch your score improve.
Explanations and feedback can be in your own language (Urdu, Hindi, Arabic, ...).

Run:  streamlit run app.py
"""

import json
import os

import pandas as pd
import streamlit as st
from groq import Groq

try:  # optional: loads GROQ_API_KEY from a .env file
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

try:  # optional: PDF upload support
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

st.set_page_config(page_title="QuizMentor", page_icon="🎓", layout="centered")

# ------------------------------------------------------------------ config
# Groq retires models from time to time, so the app loads the live model list from
# your account. These are only the preferred defaults (first one available is used).
PREFERRED_MODELS = [
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
]
NON_CHAT_KEYWORDS = ("whisper", "tts", "guard", "orpheus", "playai", "compound", "embed")
LANGUAGES = [
    "English", "Urdu", "Hindi", "Arabic", "Bengali",
    "Turkish", "Spanish", "French", "German", "Chinese",
]
WEAK_THRESHOLD = 70  # topics scoring below this % are "weak"
MAX_NOTES_CHARS = 12000

SAMPLE_NOTES = """Transformers are a neural network architecture introduced in the paper
"Attention Is All You Need" (2017). Unlike RNNs, they process all tokens in parallel,
which makes training much faster. The core idea is self-attention: every token computes
Query, Key and Value vectors. Attention scores are the dot product of Queries and Keys,
scaled by the square root of the key dimension, passed through softmax, and used to
weight the Values. Multi-head attention runs several attention operations in parallel so
the model can focus on different relationships at once. Because there is no recurrence,
positional encodings are added to the embeddings to give the model word-order information.
A transformer has an encoder and a decoder; BERT uses only the encoder (good for
understanding tasks), while GPT uses only the decoder (good for text generation).

Prompt engineering is the practice of designing inputs to get better outputs from large
language models. Zero-shot prompting gives no examples, few-shot prompting includes a few
examples, and chain-of-thought prompting asks the model to reason step by step.
Temperature controls randomness: low values give focused, deterministic output while high
values give more creative output. Retrieval-Augmented Generation (RAG) reduces
hallucinations by retrieving relevant documents from a knowledge base and adding them to
the prompt before generation. Fine-tuning updates the model's weights on task-specific
data, while RAG leaves the weights unchanged.
"""


# ------------------------------------------------------------------ LLM helpers
def get_client(api_key: str) -> Groq:
    return Groq(api_key=api_key)


@st.cache_data(ttl=600, show_spinner=False)
def fetch_chat_models(api_key: str):
    """Ask Groq which text-chat models this key can use right now."""
    try:
        ids = [m.id for m in Groq(api_key=api_key).models.list().data]
    except Exception:
        return []
    chat = [i for i in ids if not any(k in i.lower() for k in NON_CHAT_KEYWORDS)]
    preferred = [m for m in PREFERRED_MODELS if m in chat]
    others = sorted(m for m in chat if m not in preferred)
    return preferred + others


def llm_json(client, model, system, user, temperature=0.4, retries=2):
    """Call Groq in JSON mode and return the parsed dict (retries on bad JSON)."""
    last_error = None
    for _ in range(retries + 1):
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
            temperature=temperature,
        )
        try:
            return json.loads(resp.choices[0].message.content)
        except json.JSONDecodeError as e:
            last_error = e
    raise last_error


def clean_questions(raw):
    """Validate whatever the model returned so the UI never crashes."""
    cleaned = []
    for q in raw:
        try:
            topic = str(q.get("topic", "General")).strip() or "General"
            if q["type"] == "mcq":
                options = [str(o) for o in q["options"]][:4]
                idx = int(q["answer_index"])
                if len(options) < 2 or not 0 <= idx < len(options):
                    continue
                cleaned.append({
                    "type": "mcq", "topic": topic, "question": str(q["question"]),
                    "options": options, "answer_index": idx,
                    "explanation": str(q.get("explanation", "")),
                })
            elif q["type"] == "short":
                cleaned.append({
                    "type": "short", "topic": topic, "question": str(q["question"]),
                    "model_answer": str(q.get("model_answer", "")),
                })
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    if not cleaned:
        raise ValueError("The model returned no usable questions. Please try again.")
    return cleaned


def generate_quiz(client, model, notes, n, difficulty, language, focus_topics=None):
    n_short = 2 if n >= 5 else 1
    n_mcq = n - n_short

    if focus_topics:
        focus = (
            "ADAPTIVE RETEST: ask questions ONLY about these weak topics and use "
            f"exactly these strings as the 'topic' labels: {json.dumps(focus_topics)}. "
            "Ask NEW questions that approach the concepts from a different angle."
        )
    else:
        focus = (
            "Cover the whole text. Use short topic labels (2-4 words) and reuse the "
            "same label for questions about the same concept."
        )

    system = "You are an expert teacher who writes fair exam questions. Reply ONLY with valid JSON."
    user = f"""
Create a {difficulty} quiz from the NOTES below with exactly {n_mcq} multiple-choice
questions (4 options each) and {n_short} short-answer questions.
{focus}

Rules:
- Questions and options are written in English.
- The "explanation" and "model_answer" fields are written in {language} (use its native script).
- Randomize which option is correct (do not always use index 0).
- Base every question only on the NOTES.

Return JSON in exactly this shape:
{{"questions": [
  {{"type": "mcq", "topic": "string", "question": "string",
    "options": ["string", "string", "string", "string"],
    "answer_index": 0, "explanation": "string"}},
  {{"type": "short", "topic": "string", "question": "string",
    "model_answer": "string"}}
]}}

NOTES:
{notes[:MAX_NOTES_CHARS]}
"""
    data = llm_json(client, model, system, user)
    return clean_questions(data.get("questions", []))


def grade_short_answers(client, model, items, language):
    system = "You are a fair, encouraging examiner. Reply ONLY with valid JSON."
    user = f"""
Grade each student answer from 0 to 10 by comparing it with the model answer.
Give 1-2 sentences of feedback in {language} (native script) saying what was right
and what was missing. If the student gave no answer, score 0.

Return: {{"results": [{{"id": 0, "score": 0, "feedback": "string"}}]}}

ANSWERS:
{json.dumps(items, ensure_ascii=False)}
"""
    data = llm_json(client, model, system, user, temperature=0.2)
    graded = {}
    for r in data.get("results", []):
        try:
            graded[int(r["id"])] = {
                "score": max(0, min(10, int(round(float(r["score"]))))),
                "feedback": str(r.get("feedback", "")),
            }
        except (KeyError, TypeError, ValueError):
            continue
    return graded


def make_study_plan(client, model, topic_scores, language):
    system = "You are a friendly personal study coach. Reply ONLY with valid JSON."
    user = f"""
A student just finished a quiz. Topic scores (percent): {json.dumps(topic_scores, ensure_ascii=False)}

Write in {language} (native script). Return:
{{"plan": ["3 to 5 short, concrete revision steps focused on the weakest topics"],
  "motivation": "one short encouraging sentence"}}
"""
    data = llm_json(client, model, system, user)
    plan = [str(s) for s in data.get("plan", [])][:6]
    return plan, str(data.get("motivation", ""))


def make_cheatsheet(client, model, notes, weak_topics, language):
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You write clear, compact study cheat sheets in Markdown."},
            {"role": "user", "content": (
                f"Using ONLY the notes below, write a one-page cheat sheet in {language} "
                f"(native script) covering these weak topics: {', '.join(weak_topics)}. "
                "Use short bullet points, key definitions and one tiny example per topic.\n\n"
                f"NOTES:\n{notes[:MAX_NOTES_CHARS]}"
            )},
        ],
        temperature=0.3,
    )
    return resp.choices[0].message.content


def friendly_error(e: Exception) -> str:
    msg = str(e)
    low = msg.lower()
    if "401" in msg or "invalid_api_key" in low or "authentication" in low:
        return "Your Groq API key looks invalid. Check it in the sidebar."
    if "429" in msg or "rate" in low and "limit" in low:
        return "Groq rate limit reached. Wait a few seconds and try again."
    return f"Something went wrong: {msg}"


# ------------------------------------------------------------------ file helpers
def read_uploaded_file(uploaded) -> str:
    if uploaded is None:
        return ""
    if uploaded.name.lower().endswith(".pdf"):
        if PdfReader is None:
            st.warning("Install pypdf to read PDFs:  pip install pypdf")
            return ""
        reader = PdfReader(uploaded)
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return uploaded.read().decode("utf-8", errors="ignore")


# ------------------------------------------------------------------ session state
DEFAULTS = {
    "questions": None,
    "round_no": 1,
    "result": None,
    "history": None,
    "notes_used": "",
    "cheatsheet": None,
    "focus_topics": None,
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = [] if key == "history" else value


def reset_all():
    for key, value in DEFAULTS.items():
        st.session_state[key] = [] if key == "history" else value


def load_sample():
    st.session_state["notes_input"] = SAMPLE_NOTES


# ------------------------------------------------------------------ evaluation
def evaluate(client, model, language):
    questions = st.session_state.questions
    rnd = st.session_state.round_no
    details, short_items = [], []

    for i, q in enumerate(questions):
        ans = st.session_state.get(f"r{rnd}_q{i}")
        if q["type"] == "mcq":
            correct = ans == q["answer_index"]
            details.append({
                "i": i, "type": "mcq", "topic": q["topic"], "question": q["question"],
                "score": 10 if correct else 0,
                "chosen": q["options"][ans] if ans is not None else "(no answer)",
                "correct_text": q["options"][q["answer_index"]],
                "explanation": q["explanation"],
            })
        else:
            details.append({
                "i": i, "type": "short", "topic": q["topic"], "question": q["question"],
                "score": 0, "student": (ans or "").strip(),
                "model_answer": q["model_answer"], "feedback": "",
            })
            short_items.append({
                "id": i, "question": q["question"], "model_answer": q["model_answer"],
                "student_answer": (ans or "").strip() or "(no answer)",
            })

    if short_items:
        graded = grade_short_answers(client, model, short_items, language)
        for d in details:
            if d["type"] == "short":
                g = graded.get(d["i"], {"score": 0, "feedback": "Could not be graded."})
                d["score"], d["feedback"] = g["score"], g["feedback"]

    # per-topic percentage
    by_topic = {}
    for d in details:
        by_topic.setdefault(d["topic"], []).append(d["score"])
    topic_scores = {t: round(10 * sum(s) / len(s)) for t, s in by_topic.items()}
    weak = [t for t, p in topic_scores.items() if p < WEAK_THRESHOLD]
    overall = round(10 * sum(d["score"] for d in details) / len(details))

    plan, motivation = make_study_plan(client, model, topic_scores, language)

    result = {
        "details": details, "topic_scores": topic_scores, "weak_topics": weak,
        "overall": overall, "plan": plan, "motivation": motivation,
    }
    st.session_state.history.append(
        {"round": rnd, "overall": overall, "topic_scores": topic_scores}
    )
    return result


# ------------------------------------------------------------------ results UI
def show_results(result):
    history = st.session_state.history
    prev = history[-2]["overall"] if len(history) >= 2 else None

    st.header(f"📊 Round {st.session_state.round_no} results")
    c1, c2 = st.columns(2)
    c1.metric("Score", f"{result['overall']}%",
              delta=f"{result['overall'] - prev:+d}% vs last round" if prev is not None else None)
    c2.metric("Weak topics", len(result["weak_topics"]))
    st.progress(result["overall"] / 100)

    st.subheader("Question review")
    for d in result["details"]:
        label = f"Q{d['i'] + 1} · {d['topic']} · {d['score']}/10"
        with st.expander(label, expanded=d["score"] < 10):
            st.markdown(f"**{d['question']}**")
            if d["type"] == "mcq":
                if d["score"] == 10:
                    st.success(f"Correct ✅  {d['correct_text']}")
                else:
                    st.error(f"You chose: {d['chosen']}")
                    st.info(f"Correct answer: {d['correct_text']}")
                if d["explanation"]:
                    st.write(d["explanation"])
            else:
                st.write(f"**Your answer:** {d['student'] or '(no answer)'}")
                st.info(d["feedback"])
                st.caption(f"Model answer: {d['model_answer']}")

    st.subheader("🔍 Topic performance")
    topic_df = pd.DataFrame(
        {"Topic": list(result["topic_scores"].keys()),
         "Score %": list(result["topic_scores"].values())}
    ).set_index("Topic")
    st.bar_chart(topic_df)
    if result["weak_topics"]:
        st.warning("Weak topics: " + ", ".join(result["weak_topics"]))
    else:
        st.success("No weak topics. Great job! 🎉")

    st.subheader("🗓️ Your revision plan")
    for step in result["plan"]:
        st.write(f"- {step}")
    if result["motivation"]:
        st.success(result["motivation"])

    if len(history) >= 1:
        st.subheader("📈 Progress across rounds")
        prog = pd.DataFrame(
            {"Round": [f"Round {h['round']}" for h in history],
             "Score %": [h["overall"] for h in history]}
        ).set_index("Round")
        st.bar_chart(prog)
        if len(history) >= 2:
            table = pd.DataFrame(
                {f"Round {h['round']}": h["topic_scores"] for h in history}
            )
            st.caption("Topic score (%) per round")
            st.dataframe(table.fillna("-"))


# ------------------------------------------------------------------ app UI
st.title("🎓 QuizMentor")
st.caption("Paste notes → take a quiz → get a plan → retest only your weak topics.")

with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("Groq API Key", type="password",
                            value=os.getenv("GROQ_API_KEY", ""),
                            help="Free key: console.groq.com")
    available_models = fetch_chat_models(api_key) if api_key else []
    if available_models:
        model = st.selectbox("Model", available_models,
                             help="Loaded live from your Groq account. "
                                  "The first one is the recommended default.")
    else:
        model = st.text_input("Model", value=PREFERRED_MODELS[0],
                              help="Enter a valid API key to load the list of available models.")
    language = st.selectbox("Explanation language", LANGUAGES,
                            help="Questions stay in English. Explanations, feedback and "
                                 "the study plan are written in this language.")
    difficulty = st.selectbox("Difficulty", ["easy", "medium", "hard"], index=1)
    n_questions = st.slider("Questions per round", 4, 10, 6)
    st.divider()
    st.button("🔄 Start over", on_click=reset_all)

has_quiz = st.session_state.questions is not None

with st.expander("📚 Your study material", expanded=not has_quiz):
    st.text_area("Paste your notes", height=200, key="notes_input",
                 placeholder="Paste lecture notes, a chapter, an article...")
    st.button("Load sample notes (for demo)", on_click=load_sample)
    uploaded = st.file_uploader("...or upload a PDF / TXT file", type=["pdf", "txt"])

    if st.button("Generate Quiz", type="primary"):
        text = (st.session_state.get("notes_input", "") + "\n" + read_uploaded_file(uploaded)).strip()
        if not api_key:
            st.warning("Add your Groq API key in the sidebar.")
        elif len(text) < 100:
            st.warning("Please provide at least a few lines of notes (100+ characters).")
        else:
            success = False
            with st.spinner("Creating your quiz..."):
                try:
                    qs = generate_quiz(get_client(api_key), model, text,
                                       n_questions, difficulty, language)
                    reset_all()
                    st.session_state.questions = qs
                    st.session_state.notes_used = text
                    success = True
                except Exception as e:
                    st.error(friendly_error(e))
            if success:
                st.rerun()

# ---- quiz form
if st.session_state.questions is not None and st.session_state.result is None:
    rnd = st.session_state.round_no
    st.divider()
    st.header(f"📝 Round {rnd}")
    if st.session_state.focus_topics:
        st.info("🎯 Adaptive retest on your weak topics: "
                + ", ".join(st.session_state.focus_topics))

    with st.form(f"quiz_form_{rnd}"):
        for i, q in enumerate(st.session_state.questions):
            st.markdown(f"**Q{i + 1}. {q['question']}**")
            st.caption(f"Topic: {q['topic']}")
            if q["type"] == "mcq":
                opts = q["options"]
                st.radio("Choose one", list(range(len(opts))),
                         format_func=lambda k, o=opts: o[k], index=None,
                         key=f"r{rnd}_q{i}", label_visibility="collapsed")
            else:
                st.text_area("Your answer", key=f"r{rnd}_q{i}",
                             label_visibility="collapsed")
            st.write("")
        submitted = st.form_submit_button("Submit answers", type="primary")

    if submitted:
        if not api_key:
            st.warning("Add your Groq API key in the sidebar.")
        else:
            ok = False
            with st.spinner("Grading your answers..."):
                try:
                    st.session_state.result = evaluate(get_client(api_key), model, language)
                    ok = True
                except Exception as e:
                    st.error(friendly_error(e))
            if ok:
                st.rerun()

# ---- results + adaptive retest
if st.session_state.result is not None:
    st.divider()
    result = st.session_state.result
    show_results(result)

    st.divider()
    st.subheader("What next?")
    col1, col2 = st.columns(2)

    with col1:
        label = ("🎯 Adaptive retest (weak topics only)" if result["weak_topics"]
                 else "🚀 Try a harder quiz on everything")
        if st.button(label, type="primary"):
            focus = result["weak_topics"] or None
            ok = False
            with st.spinner("Building your next round..."):
                try:
                    qs = generate_quiz(
                        get_client(api_key), model, st.session_state.notes_used,
                        n_questions, "hard" if not focus else difficulty,
                        language, focus_topics=focus)
                    st.session_state.questions = qs
                    st.session_state.round_no += 1
                    st.session_state.result = None
                    st.session_state.cheatsheet = None
                    st.session_state.focus_topics = focus
                    ok = True
                except Exception as e:
                    st.error(friendly_error(e))
            if ok:
                st.rerun()

    with col2:
        if result["weak_topics"]:
            if st.button("📄 Make cheat sheet for weak topics"):
                with st.spinner("Writing your cheat sheet..."):
                    try:
                        st.session_state.cheatsheet = make_cheatsheet(
                            get_client(api_key), model, st.session_state.notes_used,
                            result["weak_topics"], language)
                    except Exception as e:
                        st.error(friendly_error(e))

    if st.session_state.cheatsheet:
        st.markdown("### 📄 Cheat sheet")
        st.markdown(st.session_state.cheatsheet)
        st.download_button("Download cheat sheet (.md)", st.session_state.cheatsheet,
                           file_name="cheatsheet.md", mime="text/markdown")
