"""
app.py
------
KanglishAI — Kannada-English Code-Mixed Conversational AI & NLP Suite.

Three main sections:
1. Kanglish Chat (Gemini conversational AI + optional Message Insights)
2. Text Intelligence (Language ID, Sentiment, Emotion, Toxicity, Kanglish Normalization)
3. Model Evaluation (Dataset stats, model comparison, confusion matrices, reports)
"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st

from chatbot.conversation import ChatTurnResult, process_chat_turn
from chatbot.llm_engine import DEFAULT_PROVIDER, PRIMARY_MODEL, get_provider_status
from evaluation.metrics import (
    build_model_comparison_table,
    load_all_model_metrics,
    plot_confusion_matrix,
)
from evaluation.native_review import REVIEW_STATUSES, update_review_row, validate_review_csv
from evaluation.research_experiment import (
    load_normalization_examples,
    load_normalization_experiment,
    run_normalization_ablation_experiment,
)
from model_training import train_all_models, train_custom_csv_model
from nlp.analyzer import FullTextAnalysis, analyze_text
from nlp.vocabulary import (
    VocabularyWordExists,
    add_vocabulary_word,
    export_vocabulary,
    get_vocabulary_word,
    import_vocabulary,
    list_vocabulary,
    list_vocabulary_history,
    normalize_word,
    report_incorrect_meaning,
    restore_vocabulary_history,
    update_vocabulary_entry,
    update_vocabulary_meaning,
)

st.set_page_config(
    page_title="KanglishAI — Kannada-English NLP & Chat",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, restrained styling with Kannada Unicode font support and navy/indigo accents
st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        font-family: 'Inter', 'Noto Sans Kannada', 'Nirmala UI', 'Tunga', sans-serif;
    }
    .stApp {
        background-color: #f8fafc;
        color: #0f172a;
    }
    .kanglish-brand {
        font-size: 1.35rem;
        font-weight: 700;
        color: #1e3a8a;
        letter-spacing: -0.02em;
        margin-bottom: 0.15rem;
    }
    .kanglish-sub {
        font-size: 0.82rem;
        color: #475569;
        margin-bottom: 1rem;
    }
    .welcome-box {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 2rem 2rem 1.5rem 2rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        margin: 1rem 0 1.25rem 0;
        text-align: center;
    }
    .welcome-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #1e3a8a;
        margin-bottom: 0.4rem;
    }
    .welcome-subtitle {
        font-size: 1rem;
        color: #475569;
        margin-bottom: 0.25rem;
    }
    [data-testid="stChatMessage"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.85rem 1.1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SUGGESTED_PROMPTS = [
    "Nange Python kalibeku",
    "Ivattu weather hegide?",
    "Nanage machine learning explain madi",
    "This project tumba interesting ide",
    "Naanu coding practice madbeku",
]

TEXT_INTEL_EXAMPLES = [
    ("Question (Mixed)", "Nale college ge barthiya?"),
    ("Positive Praise", "This movie tumba chennagide"),
    ("Difficulty", "Nanage this subject is very difficult"),
    ("Happy", "Ivattu full happy agiddini"),
    ("Sadness", "Exam result nodi tumba bejar aaythu"),
    ("Kannada Script", "ಈ ಸಿನಿಮಾ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ, must watch!"),
]

LANG_COLORS = {
    "Kannada": "#1e3a8a",
    "English": "#0f766e",
    "Unknown": "#64748b",
    "Number": "#6366f1",
}


def _init_session_state() -> None:
    if "chats" not in st.session_state:
        first_id = str(uuid.uuid4())[:8]
        st.session_state["chats"] = {
            first_id: {"title": "New Conversation", "messages": []}
        }
        st.session_state["active_chat_id"] = first_id
    if "response_language" not in st.session_state:
        st.session_state["response_language"] = "English"
    if "selected_chat_model" not in st.session_state:
        st.session_state["selected_chat_model"] = PRIMARY_MODEL
    if "nav_section" not in st.session_state:
        st.session_state["nav_section"] = "Kanglish Chat"
    elif st.session_state["nav_section"] not in {"Kanglish Chat", "Text Intelligence", "Model Evaluation"}:
        st.session_state["nav_section"] = "Kanglish Chat"


def _create_new_chat() -> None:
    new_id = str(uuid.uuid4())[:8]
    st.session_state["chats"][new_id] = {"title": "New Conversation", "messages": []}
    st.session_state["active_chat_id"] = new_id


def _clear_active_chat() -> None:
    cid = st.session_state["active_chat_id"]
    st.session_state["chats"][cid] = {"title": "New Conversation", "messages": []}


def _trim_chat_history(messages: List[Dict[str, Any]], max_messages: int = 40) -> List[Dict[str, Any]]:
    """Keep recent conversation turns bounded to avoid unbounded session memory."""
    return messages[-max_messages:]


@st.cache_data(ttl=15, show_spinner=False)
def _cached_provider_status(provider: str, preferred_model: str):
    return get_provider_status(provider=provider, preferred_model=preferred_model)


@st.cache_resource(show_spinner=False)
def _cached_analyze_text(text: str, use_transformer: bool) -> FullTextAnalysis:
    return analyze_text(text, use_transformer_toxicity=use_transformer)


def _meaning_from_user_reply(word: str, reply: str) -> str:
    """Accept natural explanations while stripping common explicit prefixes."""
    meaning = reply.strip()
    prefixes = [
        rf"^{re.escape(word)}\s+(?:means|is)\s+",
        r"^(?:meaning\s*[:=]|it means\s+|means\s+|artha\s*[:=])\s*",
    ]
    for prefix in prefixes:
        meaning = re.sub(prefix, "", meaning, count=1, flags=re.IGNORECASE).strip()
    return meaning


def render_vocabulary_management() -> None:
    st.subheader("Community Vocabulary")
    st.caption("Persistent SQLite entries. Case and outer punctuation are normalized; spelling variants remain distinct.")
    st.download_button("Export JSON", export_vocabulary("json"), "kanglish_vocabulary.json", "application/json")
    st.download_button("Export CSV", export_vocabulary("csv"), "kanglish_vocabulary.csv", "text/csv")
    uploaded = st.file_uploader("Import JSON or CSV", type=["json", "csv"], key="vocabulary_import")
    if uploaded is not None and st.button("Import entries", key="vocabulary_import_button"):
        try:
            imported = import_vocabulary(uploaded.getvalue().decode("utf-8"), uploaded.name.rsplit(".", 1)[-1])
            st.success(f"Added {imported['added']}; skipped {imported['skipped_existing']}; invalid {imported['invalid']}.")
            st.rerun()
        except (ValueError, UnicodeDecodeError) as exc:
            st.error(f"Import failed: {exc}")
    search = st.text_input("Search words or meanings", key="vocabulary_search")
    entries = list_vocabulary(search)
    if not entries:
        st.info("No matching vocabulary entries yet. Add unfamiliar words through Kanglish Chat.")
        return
    st.dataframe(pd.DataFrame(entries), width="stretch", hide_index=True)
    st.subheader("Edit or review a saved meaning")
    selected_word = st.selectbox("Word", [entry["word"] for entry in entries])
    selected = next(entry for entry in entries if entry["word"] == selected_word)
    statuses = ["user_contributed", "verified", "disputed"]
    with st.form(f"edit_vocabulary_{selected_word}"):
        meaning = st.text_area("Meaning", value=selected["meaning"])
        example = st.text_area("Example sentence", value=selected["example_sentence"])
        notes = st.text_area("Usage notes / context", value=selected["usage_notes"])
        status = st.selectbox("Review status", statuses, index=statuses.index(selected["review_status"]))
        confirmed = st.checkbox(f"Confirm changes to {selected_word}")
        submitted = st.form_submit_button("Save entry", disabled=not confirmed)
    if submitted:
        try:
            update_vocabulary_entry(selected_word, meaning, example, notes, review_status=status)
            st.success(f"Updated {selected_word}; the previous version is in history.")
            st.rerun()
        except (ValueError, KeyError) as exc:
            st.error(str(exc))
    if st.button("Report meaning as incorrect", key=f"report_{selected_word}"):
        report_incorrect_meaning(selected_word, "Reported from vocabulary manager")
        st.warning("Marked as disputed; the chatbot will request clarification.")
        st.rerun()
    history = list_vocabulary_history(selected_word)
    with st.expander(f"Change history ({len(history)} records)"):
        if history:
            st.dataframe(pd.DataFrame(history), width="stretch", hide_index=True)
            old = st.selectbox("Version", history, format_func=lambda row: f"#{row['history_id']} ? {row['action']} ? {row['changed_at']}", key=f"history_{selected_word}")
            if st.button("Restore version", key=f"restore_{selected_word}"):
                restore_vocabulary_history(old["history_id"])
                st.success("Version restored; the previous entry remains in history.")
                st.rerun()

def _render_token_badges(token_details: List[Dict[str, str]]) -> None:
    badges = []
    for item in token_details:
        lang = item["language"]
        color = LANG_COLORS.get(lang, "#64748b")
        tok = item["token"]
        badges.append(
            f"<span style='display:inline-block; background:{color}14; "
            f"border:1px solid {color}66; color:{color}; border-radius:6px; "
            f"padding:2px 8px; margin:2px; font-size:0.86rem;'>"
            f"<b>{tok}</b> <small>({lang})</small></span>"
        )
    st.markdown(" ".join(badges), unsafe_allow_html=True)


def _render_message_insights(analysis: FullTextAnalysis) -> None:
    with st.expander("Message Insights (Language, Sentiment, Emotion, Toxicity & Normalization)"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Language", analysis.language.sentence_label)
        c2.metric(
            "Sentiment",
            analysis.sentiment.label,
            f"{analysis.sentiment.confidence:.1%}",
        )
        c3.metric(
            "Emotion",
            analysis.emotion.label,
            f"{analysis.emotion.confidence:.1%}",
        )
        c4.metric(
            "Toxicity",
            analysis.toxicity.label,
            f"{analysis.toxicity.confidence:.1%}",
        )
        pi = analysis.phrase_interpretation
        phrase_display = (
            f"{pi.contextual_meaning} *(confidence: {pi.confidence})*"
            if pi.contextual_meaning
            else f"Uncertain ({pi.uncertainty_note})"
        )
        st.markdown(
            f"**Original:** `{analysis.normalization.original_text}`  \n"
            f"**Normalized Kanglish:** `{analysis.normalization.normalized_text}`  \n"
            f"**Phrase Interpretation:** {phrase_display}  \n"
            f"**Word-by-Word Gloss:** {analysis.gloss.literal_gloss}"
        )


def render_kanglish_chat() -> None:
    h_col1, h_col2 = st.columns([2.2, 1])
    with h_col1:
        st.title("Kanglish Chat")
        st.caption(
            "Converse naturally in Romanized Kannada (Kanglish), Kannada Unicode, or English."
        )
    with h_col2:
        st.session_state["response_language"] = st.radio(
            "Response Language",
            ["English", "Kannada"],
            index=0 if st.session_state["response_language"] == "English" else 1,
            horizontal=True,
        )

    preferred_model = st.session_state["selected_chat_model"]
    provider_status = _cached_provider_status(DEFAULT_PROVIDER, preferred_model)
    if provider_status.is_ready:
        st.caption(f"Provider: {provider_status.display_name} · Model: {provider_status.active_model}")
    else:
        with st.container(border=True):
            st.warning(provider_status.status_message)
            st.markdown(provider_status.setup_instructions)
            st.caption(
                "Chat generation needs Gemini. Text Intelligence and Model Evaluation run locally."
            )

    active_id = st.session_state["active_chat_id"]
    chat_obj = st.session_state["chats"][active_id]
    messages: List[Dict[str, Any]] = chat_obj["messages"]

    pending_prompt: str | None = None

    if not messages:
        st.markdown(
            """
            <div class="welcome-box">
                <div class="welcome-title">Namaskara! How can I help you today?</div>
                <div class="welcome-subtitle">
                    Chat naturally in Kanglish. I'll understand and respond in your preferred language.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("**Try a suggested prompt:**")
        p_cols = st.columns(len(SUGGESTED_PROMPTS))
        for idx, prompt_text in enumerate(SUGGESTED_PROMPTS):
            if p_cols[idx].button(prompt_text, key=f"sugg_{idx}", width="stretch"):
                pending_prompt = prompt_text

    for msg in messages:
        with st.chat_message(msg["role"]):
            if msg.get("error"):
                st.error(msg["error"])
            else:
                st.markdown(msg["content"])
            if msg.get("model_used"):
                st.caption(f"Model: {msg['model_used']} | Language: {msg.get('language', 'English')}")
            if msg.get("analysis") is not None:
                _render_message_insights(msg["analysis"])

    pending_vocab = chat_obj.get("pending_vocabulary")
    chat_placeholder = (
        f"Explain what '{pending_vocab['word']}' means, or type cancel..."
        if pending_vocab
        else "Type a message in Kanglish, Kannada, or English..."
    )
    typed_prompt = st.chat_input(chat_placeholder)
    user_input = pending_prompt or typed_prompt

    if user_input is not None:
        if not user_input.strip():
            st.warning("Please enter a non-empty message.")
            return

        if chat_obj["title"] == "New Conversation":
            chat_obj["title"] = user_input.strip()[:36] + ("..." if len(user_input.strip()) > 36 else "")

        messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        history_for_llm = [
            {"role": m["role"], "content": m["content"]}
            for m in _trim_chat_history(messages[:-1])
            if m["role"] in ("user", "assistant")
        ]

        turn = None
        manual_reply = None
        saved_notice = ""
        user_message_for_turn = user_input
        history_for_turn = history_for_llm
        pending_vocab = chat_obj.get("pending_vocabulary")
        if pending_vocab:
            word = normalize_word(pending_vocab["word"])
            response = user_input.strip()
            response_control = response.casefold()
            if pending_vocab.get("state") == "confirm_update":
                if response_control in {"yes", "y", "confirm", "update"}:
                    saved = update_vocabulary_meaning(
                        word, pending_vocab["proposed_meaning"]
                    )
                    user_message_for_turn = pending_vocab["original_message"]
                    saved_notice = f"Updated the saved meaning for “{saved['word']}”."
                    del chat_obj["pending_vocabulary"]
                    history_for_turn = history_for_llm + [
                        {"role": "user", "content": response}
                    ]
                elif response_control in {"no", "n", "cancel"}:
                    del chat_obj["pending_vocabulary"]
                    manual_reply = "I left the saved meaning unchanged."
                else:
                    manual_reply = (
                        f"Update “{word}” to “{pending_vocab['proposed_meaning']}”? "
                        "Reply yes to update or no to keep the current meaning."
                    )
            elif response_control in {"cancel", "skip"}:
                del chat_obj["pending_vocabulary"]
                manual_reply = "Cancelled the vocabulary entry. You can continue chatting."
            else:
                proposed_meaning = _meaning_from_user_reply(word, response)
                if not proposed_meaning:
                    manual_reply = "Please enter a meaning, or type cancel to skip saving it."
                else:
                    existing = get_vocabulary_word(word)
                    if existing:
                        chat_obj["pending_vocabulary"] = {
                            **pending_vocab,
                            "state": "confirm_update",
                            "proposed_meaning": proposed_meaning,
                        }
                        manual_reply = (
                            f"“{word}” already has the meaning “{existing['meaning']}”. "
                            f"Replace it with “{proposed_meaning}”? Reply yes or no."
                        )
                    else:
                        try:
                            saved = add_vocabulary_word(
                                word,
                                proposed_meaning,
                                example_sentence=pending_vocab.get("original_message", ""),
                                usage_notes="Meaning provided in the sentence context shown above.",
                                source="chat_contribution",
                            )
                        except VocabularyWordExists as exc:
                            chat_obj["pending_vocabulary"] = {
                                **pending_vocab,
                                "state": "confirm_update",
                                "proposed_meaning": proposed_meaning,
                            }
                            manual_reply = (
                                f"“{word}” was saved as “{exc.meaning}”. "
                                f"Replace it with “{proposed_meaning}”? Reply yes or no."
                            )
                        else:
                            user_message_for_turn = pending_vocab["original_message"]
                            saved_notice = f"Saved “{saved['word']}” to the local vocabulary."
                            del chat_obj["pending_vocabulary"]
                            history_for_turn = history_for_llm + [
                                {"role": "user", "content": response}
                            ]

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                if manual_reply is not None:
                    turn = ChatTurnResult(
                        reply_text=manual_reply,
                        model_used="Vocabulary",
                        analysis=None,
                    )
                else:
                    turn = process_chat_turn(
                        user_message=user_message_for_turn,
                        history=history_for_turn,
                        response_language=st.session_state["response_language"],
                        preferred_model=preferred_model,
                    )

            if turn.clarification_word:
                chat_obj["pending_vocabulary"] = {
                    "word": turn.clarification_word,
                    "original_message": (
                        turn.analysis.original_text if turn.analysis else user_message_for_turn
                    ),
                    "state": "awaiting_meaning",
                }

            if turn.error_message:
                st.error(turn.error_message)
                reply_content = ""
                model_label = ""
            else:
                reply_content = "\n\n".join(
                    part for part in (saved_notice, turn.reply_text) if part
                )
                st.markdown(reply_content)
                model_label = turn.model_used
                st.caption(
                    f"Model: {model_label} | Language: {st.session_state['response_language']}"
                )
                if not turn.language_validated:
                    st.caption(
                        "⚠️ Note: The local model did not strictly match the selected output script after retries."
                    )

            if turn.analysis is not None:
                _render_message_insights(turn.analysis)

        messages.append(
            {
                "role": "assistant",
                "content": reply_content,
                "error": turn.error_message,
                "model_used": model_label,
                "language": st.session_state["response_language"],
                "analysis": turn.analysis,
            }
        )
        st.rerun()


def _render_prob_bar(probs: Dict[str, float], title: str) -> None:
    df_p = pd.DataFrame(
        {"Class": list(probs.keys()), "Confidence": list(probs.values())}
    ).sort_values("Confidence", ascending=True)
    fig = px.bar(
        df_p,
        x="Confidence",
        y="Class",
        orientation="h",
        range_x=[0, 1],
        text=df_p["Confidence"].map(lambda v: f"{v:.1%}"),
        title=title,
        color_discrete_sequence=["#1e3a8a"],
    )
    fig.update_layout(height=250, margin=dict(l=10, r=10, t=36, b=10))
    st.plotly_chart(fig, width="stretch")


def render_text_intelligence() -> None:
    st.title("Text Intelligence")
    st.caption(
        "Analyze Kannada-English code-mixed text for Language Identification, "
        "Sentiment, Emotion, Toxicity, and Kanglish Normalization."
    )

    if "ti_input" not in st.session_state:
        st.session_state["ti_input"] = "This movie tumba chennagide"

    ex_cols = st.columns(3)
    for idx, (lbl, sent) in enumerate(TEXT_INTEL_EXAMPLES):
        if ex_cols[idx % 3].button(lbl, key=f"ti_ex_{idx}", width="stretch"):
            st.session_state["ti_input"] = sent

    user_text = st.text_area(
        "Enter sentence or paragraph",
        key="ti_input",
        height=115,
        placeholder="e.g., Nange this subject tumba difficult agtide",
    )

    c_btn, c_opt = st.columns([1, 2.2])
    analyze_btn = c_btn.button("Analyze Text", type="primary", width="stretch")
    use_hf_tox = c_opt.checkbox(
        "Use Pretrained Hugging Face XLM-RoBERTa for Toxicity (optional, downloads ~1.1 GB on first run)",
        value=False,
    )

    with st.expander("Vocabulary management", expanded=False):
        render_vocabulary_management()

    if not analyze_btn:
        return

    if not user_text or not user_text.strip():
        st.error("Please enter a non-empty sentence or paragraph to analyze.")
        return

    try:
        res = _cached_analyze_text(user_text, use_hf_tox)
    except ValueError as exc:
        st.warning(str(exc))
        return
    except Exception as exc:
        st.error(
            "Unable to analyze the provided text. "
            f"The local pipeline could not complete: {type(exc).__name__}. "
            "Run `python model_training.py` to rebuild trained models."
        )
        return

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Language Profile", res.language.sentence_label)
    m2.metric("Sentiment", res.sentiment.label, f"{res.sentiment.confidence:.1%} confidence")
    m3.metric("Emotion", res.emotion.label, f"{res.emotion.confidence:.1%} confidence")
    m4.metric("Toxicity", res.toxicity.label, f"{res.toxicity.confidence:.1%} confidence")

    with st.expander("Kanglish Normalization & Phrase Interpretation", expanded=True):
        n_col1, n_col2 = st.columns(2)
        n_col1.text_area("Original Input", res.normalization.original_text, height=75, disabled=True)
        n_col2.text_area("Normalized Output", res.normalization.normalized_text, height=75, disabled=True)
        pi = res.phrase_interpretation
        if pi.contextual_meaning:
            st.success(
                f"**Contextual Phrase Interpretation ({pi.confidence} confidence):** {pi.contextual_meaning}"
            )
            st.caption(f"Matched rule: {pi.matched_rule}")
        else:
            st.warning(f"**Phrase Interpretation Uncertain:** {pi.uncertainty_note}")
        if res.normalization.changes:
            changes_df = pd.DataFrame(
                [
                    {
                        "Original Token": ch.original,
                        "Normalized Token": ch.normalized,
                        "Rule": ch.reason,
                    }
                    for ch in res.normalization.changes
                ]
            )
            st.dataframe(changes_df, width="stretch", hide_index=True)
        else:
            st.caption("No spelling variation changes were required for this input.")

    st.subheader("Language Identification & Word Gloss")
    if res.coli_word_predictions:
        st.caption("CoLI-Kanglish trained word classifier (word-level labels; held-out token-disjoint evaluation in Model Evaluation).")
        st.dataframe(pd.DataFrame(res.coli_word_predictions), width="stretch", hide_index=True)
    else:
        st.warning("The CoLI-Kanglish language classifier is unavailable; word labels are not shown.")
    l_col1, l_col2 = st.columns([1.4, 1])
    with l_col1:
        _render_token_badges(res.language.token_details)
        st.info(f"**Literal Word-by-Word Gloss:** {res.gloss.literal_gloss}")
        st.dataframe(
            pd.DataFrame(res.gloss.word_glosses),
            width="stretch",
            hide_index=True,
        )
    with l_col2:
        comp_df = pd.DataFrame(
            {
                "Language": ["Kannada", "English", "Unknown"],
                "Count": [
                    res.language.kannada_count,
                    res.language.english_count,
                    res.language.unknown_count,
                ],
            }
        )
        fig_lang = px.pie(
            comp_df,
            names="Language",
            values="Count",
            hole=0.45,
            color="Language",
            color_discrete_map=LANG_COLORS,
            title="Language Composition",
        )
        fig_lang.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_lang, width="stretch")

    st.divider()
    c_s, c_e, c_t = st.columns(3)
    with c_s:
        st.subheader("Sentiment Analysis")
        st.success(f"**{res.sentiment.label}** ({res.sentiment.confidence:.1%})")
        st.caption(f"Model: {res.sentiment.model_source}")
        _render_prob_bar(res.sentiment.probabilities, "Sentiment Probabilities")

    with c_e:
        st.subheader("Emotion Detection")
        st.info(f"**{res.emotion.label}** ({res.emotion.confidence:.1%})")
        st.caption(f"Model: {res.emotion.model_source}")
        _render_prob_bar(res.emotion.probabilities, "Emotion Probabilities")

    with c_t:
        st.subheader("Toxicity Detection")
        if res.toxicity.label == "Non-toxic language":
            st.success(f"**{res.toxicity.label}** ({res.toxicity.confidence:.1%})")
        else:
            st.warning(f"**{res.toxicity.label}** ({res.toxicity.confidence:.1%})")
        st.caption(f"Model: {res.toxicity.model_source}")
        _render_prob_bar(res.toxicity.probabilities, "Toxicity Probabilities")


def render_model_evaluation() -> None:
    st.title("Model Evaluation")
    st.caption(
        "Actual dataset statistics, test-split metrics, confusion matrices, and "
        "classification reports for the trained NLP classification models."
    )

    all_metrics = load_all_model_metrics()
    coli_metrics_path = Path(__file__).resolve().parent / "models" / "coli_kanglish_language_id_metrics.json"
    human_eval_path = Path(__file__).resolve().parent / "dataset" / "human_kanglish_eval.csv"
    normalization_review_path = Path(__file__).resolve().parent / "dataset" / "kanglish_normalization_review.csv"
    if coli_metrics_path.exists():
        coli = json.loads(coli_metrics_path.read_text(encoding="utf-8"))
        st.subheader("CoLI-Kanglish Word Language Identification")
        st.caption("Official ICON 2022 word/tag data; exact duplicate and conflicting training spellings removed, and train/test spelling overlap filtered. Scores below are held-out token-disjoint results.")
        cols = st.columns(len(coli["models"]))
        for col, (name, metrics) in zip(cols, coli["models"].items()):
            with col:
                st.markdown(f"**{name.replace('_', ' ').title()}**")
                st.metric("Accuracy", f"{metrics['accuracy']:.2%}")
                st.metric("Macro F1", f"{metrics['f1_macro']:.2%}")
                st.dataframe(pd.DataFrame.from_dict(metrics["per_class"], orient="index"), width="stretch")
        cm_name = st.selectbox("CoLI confusion matrix", list(coli["models"]), key="coli_cm_model")
        cm_metrics = coli["models"][cm_name]
        st.plotly_chart(
            plot_confusion_matrix(
                cm_metrics["confusion_matrix"],
                cm_metrics["labels"],
                title=f"CoLI-Kanglish {cm_name.replace('_', ' ').title()} — held-out test",
            ),
            width="stretch",
        )
        ablation = coli.get("normalization_ablation_logistic_regression", {})
        if ablation:
            st.markdown("**CoLI normalization comparison (Logistic Regression, same official held-out tokens)**")
            st.dataframe(pd.DataFrame([{"Input": condition.title(), "Accuracy": values["accuracy"], "Macro F1": values["f1_macro"], "Changed train words": ablation.get("changed_train_words"), "Changed test words": ablation.get("changed_test_words")} for condition, values in ablation.items() if condition in {"original", "normalized"}]), width="stretch", hide_index=True)
            st.caption(f"Normalized minus original: accuracy {ablation['delta']['accuracy']:+.4f}; macro F1 {ablation['delta']['macro_f1']:+.4f}. This is an ablation, not proof that every individual rewrite is correct.")
    pending = 0
    if human_eval_path.exists():
        human = pd.read_csv(human_eval_path).fillna("")
        reviewed = human[human["native_speaker_review_status"].astype(str).str.casefold().eq("reviewed")]
        pending = len(human) - len(reviewed)
        st.subheader("Native-speaker evaluation and normalization review")
        st.write(f"Human evaluation examples: {len(human)} total, {len(reviewed)} reviewed, {pending} pending. Normalization examples: {len(pd.read_csv(normalization_review_path)) if normalization_review_path.exists() else 0} seeded for review.")
        if reviewed.empty:
            st.info("No native-speaker-reviewed examples are available yet; human evaluation metrics are not reported.")

        review_tab, data_tab = st.tabs(["Human review", "Review data"])
        with review_tab:
            st.caption("Complete a row only as a qualified Kannada speaker. Corrected values are saved directly to the review CSV.")
            row_label = st.selectbox(
                "Example",
                human.index.tolist(),
                format_func=lambda index: f"{index + 1}. {human.loc[index, 'original_message']}",
                key="native_human_review_row",
            )
            row = human.loc[row_label]
            st.write(f"**Original:** {row['original_message']}")
            st.write(f"**Expected meaning:** {row['expected_meaning']}")
            st.write(f"**Intent:** {row['intent']}  |  **Language:** {row['language_category']}")
            st.write(f"**Clarification behavior:** {row['expected_clarification_behavior']}")
            with st.form("native_human_review_form"):
                reviewer = st.text_input("Reviewer initials or identifier", value=str(row["reviewer"]))
                corrected_meaning = st.text_area(
                    "Approved or corrected meaning",
                    value=str(row["expected_meaning"]),
                )
                status = st.selectbox(
                    "Review status",
                    REVIEW_STATUSES,
                    index=REVIEW_STATUSES.index(str(row["native_speaker_review_status"]))
                    if str(row["native_speaker_review_status"]) in REVIEW_STATUSES
                    else 0,
                )
                notes = st.text_area("Review notes", value=str(row["review_notes"]))
                save_review = st.form_submit_button("Save native-speaker review")
            if save_review:
                try:
                    validate_review_csv(human_eval_path)
                    update_review_row(
                        human_eval_path,
                        int(row_label),
                        reviewer=reviewer,
                        status=status,
                        review_notes=notes,
                        corrections={"expected_meaning": corrected_meaning.strip()},
                    )
                    st.success(f"Saved review for example {int(row_label) + 1}.")
                    st.rerun()
                except (ValueError, IndexError, pd.errors.ParserError) as exc:
                    st.error(f"Could not save review: {exc}")
        with data_tab:
            st.dataframe(human, width="stretch", hide_index=True)
    if normalization_review_path.exists():
        normalization = pd.read_csv(normalization_review_path).fillna("")
        normalization_reviewed = normalization[
            normalization["native_speaker_review_status"].astype(str).str.casefold().eq("reviewed")
        ]
        st.subheader("Normalization native-speaker review")
        st.write(
            f"{len(normalization_reviewed)} of {len(normalization)} normalization examples reviewed."
        )
        normalization_tab, normalization_data_tab = st.tabs(
            ["Normalization review", "Normalization data"]
        )
        with normalization_tab:
            row_label = st.selectbox(
                "Normalization example",
                normalization.index.tolist(),
                format_func=lambda index: f"{index + 1}. {normalization.loc[index, 'original_text']}",
                key="native_normalization_review_row",
            )
            row = normalization.loc[row_label]
            st.write(f"**Original:** {row['original_text']}")
            st.write(f"**Intended meaning:** {row['intended_meaning']}")
            with st.form("native_normalization_review_form"):
                reviewer = st.text_input(
                    "Reviewer initials or identifier",
                    value=str(row["reviewer"]),
                    key="normalization_reviewer",
                )
                corrected_normalization = st.text_area(
                    "Approved normalized text",
                    value=str(row["expected_normalized_text"]),
                    key="corrected_normalization",
                )
                status = st.selectbox(
                    "Review status",
                    REVIEW_STATUSES,
                    index=REVIEW_STATUSES.index(str(row["native_speaker_review_status"]))
                    if str(row["native_speaker_review_status"]) in REVIEW_STATUSES
                    else 0,
                    key="normalization_review_status",
                )
                notes = st.text_area(
                    "Review notes",
                    value=str(row["review_notes"]),
                    key="normalization_review_notes",
                )
                save_review = st.form_submit_button("Save normalization review")
            if save_review:
                try:
                    update_review_row(
                        normalization_review_path,
                        int(row_label),
                        reviewer=reviewer,
                        status=status,
                        review_notes=notes,
                        corrections={"expected_normalized_text": corrected_normalization.strip()},
                    )
                    st.success(f"Saved normalization review for example {int(row_label) + 1}.")
                    st.rerun()
                except (ValueError, IndexError, pd.errors.ParserError) as exc:
                    st.error(f"Could not save review: {exc}")
        with normalization_data_tab:
            st.dataframe(normalization, width="stretch", hide_index=True)
    if not all_metrics:
        st.warning("No saved evaluation reports found in `models/`.")
        if st.button("Train & Evaluate All Models", type="primary"):
            with st.spinner("Training models..."):
                train_all_models()
            st.rerun()
        return

    st.subheader("Model Comparison Overview")
    comp_df = build_model_comparison_table(all_metrics)
    st.dataframe(comp_df, width="stretch", hide_index=True)

    fig_cmp = px.bar(
        comp_df.melt(
            id_vars=["Task"],
            value_vars=["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"],
            var_name="Metric",
            value_name="Score",
        ),
        x="Task",
        y="Score",
        color="Metric",
        barmode="group",
        range_y=[0, 1],
        title="Model Performance Comparison Across Tasks",
    )
    fig_cmp.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_cmp, width="stretch")

    st.divider()
    selected_name = st.selectbox("Inspect Detailed Evaluation", list(all_metrics.keys()))
    m = all_metrics[selected_name]

    if m.get("is_demo_dataset"):
        st.warning(
            "**Demonstration Dataset:** This Emotion Detection model was trained and evaluated "
            "on a curated 240-sentence demonstration dataset (`dataset/kannada_english_emotion_demo.csv`, 80/20 split)."
        )
    else:
        st.info(
            f"**Dataset:** {m['dataset_name']} (official test split) | **Model:** {m['model_type']}"
        )

    cross_validation = m.get("cross_validation")
    if cross_validation:
        cv1, cv2, cv3, cv4 = st.columns(4)
        cv1.metric("5-fold Accuracy", f"{cross_validation['accuracy_mean']:.2%}")
        cv2.metric("Accuracy Std.", f"{cross_validation['accuracy_std']:.2%}")
        cv3.metric("5-fold Macro F1", f"{cross_validation['f1_macro_mean']:.2%}")
        cv4.metric("F1 Std.", f"{cross_validation['f1_macro_std']:.2%}")

    majority_baseline = m.get("majority_baseline")
    if majority_baseline:
        st.caption(
            f"Majority baseline — Accuracy: {majority_baseline['accuracy']:.2%}; "
            f"Macro F1: {majority_baseline['macro_f1']:.2%}"
        )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Train Samples", m["train_samples"])
    k2.metric("Test Samples", m["test_samples"])
    k3.metric("Accuracy", f"{m['accuracy']:.2%}")
    k4.metric("Macro Precision", f"{m['precision_macro']:.2%}")
    k5.metric("Macro F1", f"{m['f1_macro']:.2%}")
    with st.expander("Dataset size and class distribution"):
        st.write(f"Training samples: {m['train_samples']} · Test samples: {m['test_samples']}")
        st.write("Training class distribution")
        st.dataframe(pd.DataFrame.from_dict(m.get("train_distribution", {}), orient="index", columns=["Count"]), width="stretch")
        st.write("Test class distribution")
        st.dataframe(pd.DataFrame.from_dict(m.get("test_distribution", {}), orient="index", columns=["Count"]), width="stretch")

    col_cm, col_rep = st.columns([1.1, 1])
    with col_cm:
        fig_cm = plot_confusion_matrix(
            m["confusion_matrix"],
            m["labels"],
            title=f"{selected_name} — Confusion Matrix",
        )
        st.plotly_chart(fig_cm, width="stretch")
    with col_rep:
        st.subheader("Classification Report")
        st.code(m["classification_report_text"], language="text")

    st.divider()
    st.subheader("Research: Normalization Ablation")
    st.caption(
        "Tests whether Kanglish spelling normalization changes downstream classification. "
        "Both conditions use the same official train+dev and test partitions."
    )
    if st.button("Run Original vs. Normalized Experiment", type="primary"):
        try:
            with st.spinner("Training and evaluating six TF-IDF models on the dataset splits..."):
                run_normalization_ablation_experiment(save=True)
            st.success("Experiment completed and saved to models/normalization_experiment.json.")
        except Exception as exc:
            st.error(f"Experiment could not be completed: {exc}")
    experiment = load_normalization_experiment()
    if experiment:
        experiments = experiment.get("experiments", [])
        summary_rows = []
        for item in experiments:
            for condition in ("original", "normalized"):
                metrics = item[condition]
                summary_rows.append({
                    "Task": item["task"],
                    "Input": condition.title(),
                    "Train Samples": item["train_samples"],
                    "Test Samples": item["test_samples"],
                    "Accuracy": metrics["accuracy"],
                    "Macro Precision": metrics["precision_macro"],
                    "Macro Recall": metrics["recall_macro"],
                    "Macro F1": metrics["f1_macro"],
                })
        st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
        selected_exp = st.selectbox(
            "Confusion matrices for normalization experiment",
            experiments,
            format_func=lambda item: item["task"],
            key="normalization_exp_task",
        )
        cm_left, cm_right = st.columns(2)
        with cm_left:
            st.plotly_chart(plot_confusion_matrix(
                selected_exp["original"]["confusion_matrix"],
                selected_exp["original"]["labels"],
                title="Original Input",
            ), width="stretch")
        with cm_right:
            st.plotly_chart(plot_confusion_matrix(
                selected_exp["normalized"]["confusion_matrix"],
                selected_exp["normalized"]["labels"],
                title="Normalized Input",
            ), width="stretch")
        st.markdown("**Held-out text: original vs. normalized**")
        st.dataframe(
            load_normalization_examples(selected_exp["task"], limit=10),
            width="stretch",
            hide_index=True,
        )

    st.divider()
    with st.expander("Evaluate on Custom CSV Dataset"):
        uploaded = st.file_uploader("Upload CSV Dataset", type=["csv"])
        if uploaded is not None:
            try:
                df_up = pd.read_csv(uploaded)
                c1, c2, c3 = st.columns(3)
                text_col = c1.selectbox("Text Column", df_up.columns)
                label_col = c2.selectbox(
                    "Label Column", df_up.columns, index=min(1, len(df_up.columns) - 1)
                )
                test_pct = c3.slider("Test Split (%)", 10, 40, 20, 5)
                if st.button("Train & Evaluate Custom Model", type="primary"):
                    with st.spinner("Training custom model..."):
                        _, custom_m = train_custom_csv_model(
                            df_up,
                            text_col=text_col,
                            label_col=label_col,
                            task_name="Custom CSV Model",
                            test_size=test_pct / 100.0,
                        )
                    st.success(
                        f"Accuracy: {custom_m['accuracy']:.2%} | Macro F1: {custom_m['f1_macro']:.2%}"
                    )
                    st.plotly_chart(
                        plot_confusion_matrix(
                            custom_m["confusion_matrix"],
                            custom_m["labels"],
                            title="Custom Dataset Confusion Matrix",
                        ),
                        width="stretch",
                    )
                    st.code(custom_m["classification_report_text"], language="text")
            except Exception as exc:
                st.error(f"Could not process uploaded CSV: {exc}")


def main() -> None:
    _init_session_state()

    with st.sidebar:
        st.markdown('<div class="kanglish-brand">💬 KanglishAI</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="kanglish-sub">Kannada-English Conversational AI & NLP</div>',
            unsafe_allow_html=True,
        )

        sections = ["Kanglish Chat", "Text Intelligence", "Model Evaluation"]
        selected_section = st.radio(
            "Navigation",
            sections,
            index=sections.index(st.session_state["nav_section"]),
            label_visibility="collapsed",
        )
        st.session_state["nav_section"] = selected_section

        st.divider()

        if selected_section == "Kanglish Chat":
            c_new, c_clr = st.columns(2)
            if c_new.button("+ New Chat", width="stretch"):
                _create_new_chat()
                st.rerun()
            if c_clr.button("Clear Chat", width="stretch"):
                _clear_active_chat()
                st.rerun()

            st.markdown("**Chat History**")
            chat_ids = list(st.session_state["chats"].keys())[::-1]
            for cid in chat_ids:
                title = st.session_state["chats"][cid]["title"]
                is_active = cid == st.session_state["active_chat_id"]
                btn_type = "primary" if is_active else "secondary"
                if st.button(title, key=f"hist_{cid}", type=btn_type, width="stretch"):
                    st.session_state["active_chat_id"] = cid
                    st.rerun()

            st.divider()
            st.markdown("**Chat Provider**")
            status = _cached_provider_status(
                DEFAULT_PROVIDER, st.session_state["selected_chat_model"]
            )
            if status.is_ready:
                st.success(f"{status.display_name} · {status.active_model}")
            else:
                st.warning(status.status_message)
                st.caption(status.setup_instructions)

    if selected_section == "Kanglish Chat":
        render_kanglish_chat()
    elif selected_section == "Text Intelligence":
        render_text_intelligence()
    elif selected_section == "Model Evaluation":
        render_model_evaluation()
    else:
        render_model_evaluation()


if __name__ == "__main__":
    main()
