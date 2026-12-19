import json
import os
import re
import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

st.set_page_config(
    page_title="COVID-19 Tweet Sentiment Analyzer",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.3rem;
            font-weight: 800;
            margin-bottom: 0.2rem;
            background: linear-gradient(90deg, #1E88E5, #26A69A);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .subtitle {
            font-size: 1.02rem;
            color: #90A4AE;
            margin-bottom: 1.4rem;
        }
        .result-card {
            padding: 1.3rem;
            border-radius: 14px;
            margin-top: 0.8rem;
            margin-bottom: 1rem;
            border: 1px solid rgba(255,255,255,0.08);
        }
        .positive { background: rgba(46, 125, 50, 0.14); border-left: 6px solid #43A047; }
        .neutral  { background: rgba(30, 136, 229, 0.14); border-left: 6px solid #1E88E5; }
        .negative { background: rgba(198, 40, 40, 0.14); border-left: 6px solid #E53935; }
        .sentiment-label { font-size: 1.65rem; font-weight: 700; margin: 0; }
        .confidence-text { font-size: 0.98rem; color: #B0BEC5; margin-top: 0.25rem; }
        .clean-box {
            background: rgba(255, 255, 255, 0.04);
            padding: 0.8rem 1rem;
            border-radius: 10px;
            font-family: monospace;
            font-size: 0.9rem;
            color: #CFD8DC;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

CONTRACTIONS = {
    "aren't": "are not", "can't": "cannot", "couldn't": "could not",
    "didn't": "did not", "doesn't": "does not", "don't": "do not",
    "hadn't": "had not", "hasn't": "has not", "haven't": "have not",
    "he'd": "he would", "he'll": "he will", "he's": "he is",
    "i'd": "i would", "i'll": "i will", "i'm": "i am", "i've": "i have",
    "isn't": "is not", "it's": "it is", "let's": "let us",
    "mightn't": "might not", "mustn't": "must not", "shan't": "shall not",
    "she'd": "she would", "she'll": "she will", "she's": "she is",
    "shouldn't": "should not", "that's": "that is", "there's": "there is",
    "they'd": "they would", "they'll": "they will", "they're": "they are",
    "they've": "they have", "we'd": "we would", "we're": "we are",
    "we've": "we have", "weren't": "were not", "what's": "what is",
    "where's": "where is", "who's": "who is", "won't": "will not",
    "wouldn't": "would not", "you'd": "you would", "you'll": "you will",
    "you're": "you are", "you've": "you have",
}

CONTRACTION_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in CONTRACTIONS) + r")\b",
    re.IGNORECASE,
)

LABEL_MAP = {0: "Negative", 1: "Neutral", 2: "Positive"}
META_MAP = {
    "Positive": {"emoji": "😊", "css": "positive"},
    "Neutral": {"emoji": "😐", "css": "neutral"},
    "Negative": {"emoji": "😟", "css": "negative"},
}


def expand_contractions(text: str) -> str:
    return CONTRACTION_PATTERN.sub(lambda m: CONTRACTIONS[m.group(0).lower()], text)


def clean_text(raw_text: str) -> str:
    txt = str(raw_text).lower()
    txt = re.sub(r"https?://\S+|www\.\S+", "", txt)
    txt = re.sub(r"@\w+", "", txt)
    txt = expand_contractions(txt)
    txt = re.sub(r"[^a-z\s]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


@st.cache_resource(show_spinner="Loading DistilBERT model...")
def load_distilbert(model_dir: str = "distilbert_artifacts"):
    if not os.path.isdir(model_dir):
        return None, None, f"Folder '{model_dir}' not found."
    try:
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        model.eval()
        return model, tok, None
    except Exception as exc:
        return None, None, str(exc)


@st.cache_resource(show_spinner="Checking optional LSTM runtime...")
def try_load_lstm(lstm_dir: str = "lstm_artifacts"):
    """Safe optional loader: never crashes Streamlit Cloud if TF/Keras isn't installed."""
    if not os.path.isdir(lstm_dir):
        return None, None, "LSTM artifacts folder not included (benchmark mode active)."
    try:
        import tensorflow as tf  # type: ignore
        import pickle

        model_path = None
        for fname in ("model.keras", "lstm_model.keras", "model.h5", "lstm_model.h5"):
            candidate = os.path.join(lstm_dir, fname)
            if os.path.exists(candidate):
                model_path = candidate
                break
        if model_path is None:
            return None, None, "No Keras/H5 model file found in lstm_artifacts."

        model = tf.keras.models.load_model(model_path)
        tokenizer = None
        for tname in ("tokenizer.pkl", "tokenizer.pickle"):
            tpath = os.path.join(lstm_dir, tname)
            if os.path.exists(tpath):
                with open(tpath, "rb") as f:
                    tokenizer = pickle.load(f)
                break
        return model, tokenizer, None
    except Exception as exc:
        return None, None, f"LSTM runtime unavailable on cloud ({exc})."


def predict_distilbert(text: str, model, tok):
    cleaned = clean_text(text)
    inputs = tok(
        cleaned,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=96,
    )
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1).numpy()[0]

    pred_idx = int(np.argmax(probs))
    pred_label = LABEL_MAP[pred_idx]
    prob_dict = {LABEL_MAP[i]: float(probs[i]) for i in range(len(probs))}
    return pred_label, prob_dict, cleaned


def load_benchmark_metrics() -> pd.DataFrame:
    metrics_path = "model_comparison.json"
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return pd.DataFrame(data)
        except Exception:
            pass
    return pd.DataFrame(
        [
            {"Model": "DistilBERT (Active)", "Runtime": "PyTorch", "Notes": "Primary live inference on Streamlit Cloud"},
            {"Model": "LSTM (Artifacts)", "Runtime": "TensorFlow/Keras", "Notes": "Excluded from live cloud inference to prevent OOM"},
        ]
    )


with st.sidebar:
    st.markdown("## 🦠 Project Controls")
    model_choice = st.radio(
        "Inference Engine",
        options=["DistilBERT (Recommended)", "LSTM (Optional Local/TF)"],
        index=0,
    )
    st.divider()
    st.markdown("### ⚡ Sample Tweets")
    samples = [
        "Vaccination campaigns are progressing well and helping communities reopen safely.",
        "Daily COVID-19 bulletin released with updated testing numbers for the region.",
        "Exhausted by the prolonged restrictions and worried about new variants spreading.",
    ]
    for i, s in enumerate(samples, start=1):
        if st.button(f"Load Sample {i}", use_container_width=True):
            st.session_state["tweet_input"] = s
    st.divider()
    st.caption("Cloud-safe mode: lazy loading + no TensorFlow dependency required.")

st.markdown('<div class="main-title">COVID-19 Tweet Sentiment Dashboard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Sentiment classification with cloud-safe model loading & batch analytics</div>',
    unsafe_allow_html=True,
)

tab_live, tab_batch, tab_compare = st.tabs(
    ["📝 Live Prediction", "📂 Batch CSV", "📊 Models Overview"]
)

with tab_live:
    col_in, col_out = st.columns([1.15, 1], gap="large")

    with col_in:
        tweet_text = st.text_area(
            "Tweet text",
            key="tweet_input",
            height=170,
            placeholder="Paste a COVID-19 tweet...",
        )
        run_btn = st.button("Analyze Sentiment", type="primary", use_container_width=True)

    with col_out:
        if run_btn:
            if not tweet_text.strip():
                st.warning("Please enter a tweet first.")
            elif model_choice.startswith("DistilBERT"):
                bert_model, bert_tok, bert_err = load_distilbert()
                if bert_err or bert_model is None or bert_tok is None:
                    st.error(f"Could not load DistilBERT: {bert_err}")
                else:
                    label, probs, cleaned = predict_distilbert(tweet_text, bert_model, bert_tok)
                    meta = META_MAP[label]
                    st.markdown(
                        f"""
                        <div class="result-card {meta['css']}">
                            <div class="sentiment-label">{meta['emoji']} {label}</div>
                            <div class="confidence-text">Confidence: <b>{probs[label]*100:.2f}%</b></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    for k in ["Positive", "Neutral", "Negative"]:
                        st.write(f"{META_MAP[k]['emoji']} {k} — **{probs[k]*100:.2f}%**")
                        st.progress(probs[k])
                    with st.expander("Cleaned Text"):
                        st.markdown(f'<div class="clean-box">{cleaned or "(empty)"}</div>', unsafe_allow_html=True)
            else:
                lstm_model, lstm_tok, lstm_err = try_load_lstm()
                if lstm_err or lstm_model is None or lstm_tok is None:
                    st.info(lstm_err or "LSTM is not available in this environment.")
                    st.caption("Switch back to **DistilBERT (Recommended)** for live predictions.")
                else:
                    from tensorflow.keras.preprocessing.sequence import pad_sequences  # type: ignore

                    cleaned = clean_text(tweet_text)
                    seq = pad_sequences(lstm_tok.texts_to_sequences([cleaned]), maxlen=96)
                    probs = np.asarray(lstm_model.predict(seq, verbose=0))[0]
                    pred_idx = int(np.argmax(probs))
                    label = LABEL_MAP.get(pred_idx, str(pred_idx))
                    meta = META_MAP.get(label, {"emoji": "📌", "css": "neutral"})
                    st.markdown(
                        f"""
                        <div class="result-card {meta['css']}">
                            <div class="sentiment-label">{meta['emoji']} {label} (LSTM)</div>
                            <div class="confidence-text">Confidence: <b>{float(probs[pred_idx])*100:.2f}%</b></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        else:
            st.info("Enter text or load a sample from the sidebar, then click **Analyze Sentiment**.")

with tab_batch:
    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        col = st.selectbox("Tweet column", df.columns)
        if st.button("Run Batch Analysis", type="primary"):
            bert_model, bert_tok, bert_err = load_distilbert()
            if bert_err or bert_model is None or bert_tok is None:
                st.error(f"DistilBERT unavailable: {bert_err}")
            else:
                rows = []
                bar = st.progress(0)
                texts = df[col].astype(str).tolist()
                for idx, txt in enumerate(texts):
                    lbl, pr, _ = predict_distilbert(txt, bert_model, bert_tok)
                    rows.append({"Tweet": txt, "Sentiment": lbl, "Confidence (%)": round(pr[lbl] * 100, 2)})
                    bar.progress((idx + 1) / max(len(texts), 1))

                out_df = pd.DataFrame(rows)
                m1, m2, m3 = st.columns(3)
                m1.metric("Total", len(out_df))
                m2.metric("Positive", int((out_df["Sentiment"] == "Positive").sum()))
                m3.metric("Negative", int((out_df["Sentiment"] == "Negative").sum()))
                st.bar_chart(out_df["Sentiment"].value_counts())
                st.dataframe(out_df, use_container_width=True)
                st.download_button(
                    "Download CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="sentiment_results.csv",
                    mime="text/csv",
                )

with tab_compare:
    st.write("Summary of models in the project repository:")
    st.dataframe(load_benchmark_metrics(), use_container_width=True)
    st.caption("Tip: Add a `model_comparison.json` file in the repo root to display your exact validation metrics.")