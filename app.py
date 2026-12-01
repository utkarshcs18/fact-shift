"""
app.py - Streamlit UI for Fact-Sift (Evidence-Based Claim Verification).
"""

from __future__ import annotations

import streamlit as st

from src.verification.schemas import AnalysisResponse
from src.verification.service import (
    ML_MODEL_PATH,
    analyze_claim,
    analyze_claim_ml,
    analyze_claim_nli,
)

st.set_page_config(
    page_title="Fact-Sift — Claim Verification",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

EXAMPLE_CLAIMS = [
    "The Earth revolves around the Sun.",
    "The moon landing was a hoax.",
    "Water boils at 100°C at sea level.",
    "Humans only use 10% of their brains.",
    "Lightning never strikes the same place twice.",
]

DEFAULT_NLI_PASSAGES = [
    "Earth orbits the Sun at an average distance of about 149.6 million kilometers.",
    "Water at standard atmospheric pressure boils at 100 degrees Celsius (212 degrees Fahrenheit).",
    "Apollo 11 landed humans on the Moon in July 1969, supported by independent tracking and lunar samples.",
    "Neuroimaging studies show that virtually all regions of the human brain are active over the course of a day.",
    "Tall structures such as the Empire State Building are struck by lightning dozens of times every year.",
]

VERDICT_STYLES = {
    "SUPPORTS": {"label": "SUPPORTS", "emoji": "✅", "color": "#059669", "bg": "#ECFDF5"},
    "REFUTES": {"label": "REFUTES", "emoji": "❌", "color": "#E11D48", "bg": "#FFF1F2"},
    "NOT_ENOUGH_INFO": {
        "label": "NOT ENOUGH INFO",
        "emoji": "⚠️",
        "color": "#D97706",
        "bg": "#FFFBEB",
    },
}


def _init_state() -> None:
    if "history" not in st.session_state:
        st.session_state.history = []
    if "claim_text" not in st.session_state:
        st.session_state.claim_text = ""
    if "last_result" not in st.session_state:
        st.session_state.last_result = None


def _run_analysis(
    claim: str,
    mode: str,
    passages: list[str],
    retriever_kind: str,
    top_k: int,
) -> None:
    cleaned = claim.strip()
    if not cleaned:
        st.warning("Please enter a factual claim to verify.")
        return

    try:
        with st.spinner("Analyzing claim..."):
            if mode == "Demo (Heuristic)":
                result = analyze_claim(cleaned)
            elif mode == "ML Baseline (TF-IDF + LogReg)":
                result = analyze_claim_ml(cleaned)
            else:
                result = analyze_claim_nli(
                    cleaned,
                    passages=passages,
                    retriever_kind=retriever_kind,
                    top_k=top_k,
                )

        st.session_state.last_result = result
        st.session_state.history.insert(
            0,
            {
                "claim": result.claim,
                "verdict": result.verdict,
                "confidence": result.confidence,
                "timestamp": result.timestamp.strftime("%H:%M:%S UTC"),
            },
        )
        st.session_state.history = st.session_state.history[:100]
    except FileNotFoundError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")


def _render_result(result: AnalysisResponse) -> None:
    style = VERDICT_STYLES.get(result.verdict, VERDICT_STYLES["NOT_ENOUGH_INFO"])
    pct = int(round(result.confidence * 100))

    st.markdown(
        f"""
        <div style="
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            background-color: {style['bg']};
            border-left: 6px solid {style['color']};
            margin-bottom: 1rem;
        ">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <span style="font-size:1.2rem; font-weight:700; color:{style['color']};">
                    {style['emoji']} {style['label']}
                </span>
                <span style="font-size:0.85rem; color:#475569; background:white; padding:0.2rem 0.6rem; border-radius:6px; border:1px solid #E2E8F0;">
                    Model: <b>{result.model_used}</b>
                </span>
            </div>
            <p style="margin-top:0.75rem; margin-bottom:0.25rem; font-size:0.8rem; text-transform:uppercase; color:#64748B; font-weight:600;">
                Claim
            </p>
            <p style="margin:0; font-size:1.05rem; color:#0F172A; font-weight:500;">
                {result.claim}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_conf, col_exp = st.columns([1, 2])
    with col_conf:
        st.metric("Confidence", f"{pct}%")
        st.progress(min(max(result.confidence, 0.0), 1.0))
    with col_exp:
        st.markdown("**Explanation**")
        st.write(result.explanation)

    st.divider()
    st.subheader(f"Retrieved Evidence ({len(result.evidence)})")
    if not result.evidence:
        st.info("No evidence passages returned for this mode.")
    else:
        for idx, ev in enumerate(result.evidence, start=1):
            ev_style = VERDICT_STYLES.get(ev.verdict, VERDICT_STYLES["NOT_ENOUGH_INFO"])
            with st.container(border=True):
                top_left, top_right = st.columns([3, 1])
                with top_left:
                    source_label = ev.source or "Unknown source"
                    st.markdown(f"**#{idx} · {source_label}**")
                with top_right:
                    st.markdown(
                        f"<div style='text-align:right; color:{ev_style['color']}; font-weight:600;'>"
                        f"{ev_style['emoji']} {ev_style['label']} ({ev.confidence:.0%})"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                st.write(ev.text)
                st.caption(f"Relevance score: {ev.relevance_score:.2f}")


def main() -> None:
    _init_state()

    with st.sidebar:
        st.header("⚙️ Settings")
        mode = st.radio(
            "Verification Mode",
            options=[
                "Demo (Heuristic)",
                "ML Baseline (TF-IDF + LogReg)",
                "Retrieval + NLI Pipeline",
            ],
            index=0,
        )

        if mode == "ML Baseline (TF-IDF + LogReg)":
            if ML_MODEL_PATH.exists():
                st.success("Trained ML model found.")
            else:
                st.warning(
                    "Model not found at `models/fact_sift_ml.joblib`. "
                    "Run `python -m src.models.train_ml` to train it."
                )

        retriever_kind = "tfidf"
        top_k = 3
        nli_passages = list(DEFAULT_NLI_PASSAGES)

        if mode == "Retrieval + NLI Pipeline":
            retriever_kind = st.selectbox(
                "Retriever",
                options=["tfidf", "dense"],
                index=0,
                help="TF-IDF is instant; Dense uses Sentence-Transformers.",
            )
            top_k = st.slider("Top-k Passages", min_value=1, max_value=10, value=3)
            passages_raw = st.text_area(
                "Evidence Corpus (one passage per line)",
                value="\n".join(DEFAULT_NLI_PASSAGES),
                height=180,
            )
            nli_passages = [line.strip() for line in passages_raw.splitlines() if line.strip()]

        st.divider()
        st.header("🕒 History")
        if not st.session_state.history:
            st.caption("No claims analyzed yet.")
        else:
            if st.button("Clear History", use_container_width=True):
                st.session_state.history = []
                st.rerun()

            for i, item in enumerate(st.session_state.history):
                style = VERDICT_STYLES.get(item["verdict"], VERDICT_STYLES["NOT_ENOUGH_INFO"])
                label = f"{style['emoji']} {item['claim'][:42]}{'...' if len(item['claim']) > 42 else ''}"
                if st.button(label, key=f"hist_{i}", use_container_width=True):
                    st.session_state.claim_text = item["claim"]
                    _run_analysis(
                        item["claim"],
                        mode=mode,
                        passages=nli_passages,
                        retriever_kind=retriever_kind,
                        top_k=top_k,
                    )
                    st.rerun()

    st.title("🛡️ Fact-Sift")
    st.caption("Evidence-based claim verification system built with ML, NLI & Streamlit.")

    # Stats bar
    history = st.session_state.history
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Analyzed", len(history))
    s2.metric("Supports", sum(1 for h in history if h["verdict"] == "SUPPORTS"))
    s3.metric("Refutes", sum(1 for h in history if h["verdict"] == "REFUTES"))
    s4.metric(
        "Insufficient",
        sum(1 for h in history if h["verdict"] == "NOT_ENOUGH_INFO"),
    )

    st.divider()

    # Claim input form
    with st.form("claim_form", clear_on_submit=False):
        claim = st.text_area(
            "Enter a factual claim to verify",
            value=st.session_state.claim_text,
            max_chars=500,
            height=110,
            placeholder="e.g., The Earth revolves around the Sun.",
        )
        submitted = st.form_submit_button("Analyze Claim", type="primary", use_container_width=True)

    if submitted:
        st.session_state.claim_text = claim
        _run_analysis(
            claim,
            mode=mode,
            passages=nli_passages,
            retriever_kind=retriever_kind,
            top_k=top_k,
        )

    # Example claims
    st.markdown("**Try an example:**")
    ex_cols = st.columns(len(EXAMPLE_CLAIMS))
    for idx, example in enumerate(EXAMPLE_CLAIMS):
        if ex_cols[idx].button(example, key=f"ex_{idx}", use_container_width=True):
            st.session_state.claim_text = example
            _run_analysis(
                example,
                mode=mode,
                passages=nli_passages,
                retriever_kind=retriever_kind,
                top_k=top_k,
            )
            st.rerun()

    if st.session_state.last_result is not None:
        st.divider()
        _render_result(st.session_state.last_result)


if __name__ == "__main__":
    main()
