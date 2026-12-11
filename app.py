import json
import pickle
import re
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import contractions
from nltk.stem import WordNetLemmatizer

st.set_page_config(page_title="COVID-19 Sentiment Analyzer", page_icon="💬", layout="centered")

lem = WordNetLemmatizer()

def clean_text(raw_text):
    txt = str(raw_text).lower()
    txt = re.sub(r"https?://\S+|www\.\S+", "", txt)
    txt = re.sub(r"@\w+", "", txt)
    txt = contractions.fix(txt)
    txt = re.sub(r"[^a-z\s]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    words = [lem.lemmatize(w) for w in txt.split()]
    return " ".join(words)

@st.cache_resource
def load_lstm_bundle():
    model = tf.keras.models.load_model("lstm_artifacts/lstm_model.keras")
    with open("lstm_artifacts/tokenizer.pkl", "rb") as f:
        tok = pickle.load(f)
    with open("lstm_artifacts/label_mapping.json", "r") as f:
        mapping = json.load(f)
    mapping = {int(k): str(v) for k, v in mapping.items()}
    return model, tok, mapping

@st.cache_resource
def load_bert_bundle():
    tok = AutoTokenizer.from_pretrained("distilbert_artifacts")
    model = AutoModelForSequenceClassification.from_pretrained("distilbert_artifacts")
    model.eval()
    return model, tok

st.title("COVID-19 Tweet Sentiment Analysis")
st.write("Compare predictions between Bidirectional LSTM and DistilBERT.")

model_choice = st.selectbox("Select Model", ["DistilBERT", "Bidirectional LSTM"])
tweet_input = st.text_area("Enter a tweet or text", height=130, placeholder="Type your tweet here...")

if st.button("Analyze Sentiment"):
    if not tweet_input.strip():
        st.warning("Please enter some text first.")
    else:
        cleaned = clean_text(tweet_input)
        if model_choice == "Bidirectional LSTM":
            lstm_model, lstm_tok, label_map = load_lstm_bundle()
            seq = pad_sequences(lstm_tok.texts_to_sequences([cleaned]), maxlen=80, padding="post", truncating="post")
            probs = lstm_model.predict(seq, verbose=0)[0]
            pred_idx = int(np.argmax(probs))
            pred_label = label_map[pred_idx]
            st.success(f"Predicted Sentiment: **{pred_label}**")
            st.json({label_map[i]: round(float(probs[i]), 4) for i in range(len(probs))})
        else:
            bert_model, bert_tok = load_bert_bundle()
            label_map = {0: "Negative", 1: "Neutral", 2: "Positive"}
            inputs = bert_tok(cleaned, return_tensors="pt", truncation=True, padding=True, max_length=96)
            with torch.no_grad():
                logits = bert_model(**inputs).logits
                probs = torch.softmax(logits, dim=1).numpy()[0]
            pred_idx = int(np.argmax(probs))
            pred_label = label_map[pred_idx]
            st.success(f"Predicted Sentiment: **{pred_label}**")
            st.json({label_map[i]: round(float(probs[i]), 4) for i in range(len(probs))})