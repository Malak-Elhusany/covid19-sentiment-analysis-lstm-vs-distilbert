import re
import numpy as np
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

st.set_page_config(page_title="COVID-19 Sentiment Analyzer", layout="centered")

CONTRACTIONS = {
    "aren't": "are not",
    "can't": "cannot",
    "couldn't": "could not",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hasn't": "has not",
    "haven't": "have not",
    "he'd": "he would",
    "he'll": "he will",
    "he's": "he is",
    "i'd": "i would",
    "i'll": "i will",
    "i'm": "i am",
    "i've": "i have",
    "isn't": "is not",
    "it's": "it is",
    "let's": "let us",
    "mightn't": "might not",
    "mustn't": "must not",
    "shan't": "shall not",
    "she'd": "she would",
    "she'll": "she will",
    "she's": "she is",
    "shouldn't": "should not",
    "that's": "that is",
    "there's": "there is",
    "they'd": "they would",
    "they'll": "they will",
    "they're": "they are",
    "they've": "they have",
    "we'd": "we would",
    "we're": "we are",
    "we've": "we have",
    "weren't": "were not",
    "what's": "what is",
    "where's": "where is",
    "who's": "who is",
    "won't": "will not",
    "wouldn't": "would not",
    "you'd": "you would",
    "you'll": "you will",
    "you're": "you are",
    "you've": "you have",
}


def expand_contractions(text):
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in CONTRACTIONS) + r")\b",
        re.IGNORECASE,
    )
    return pattern.sub(lambda m: CONTRACTIONS[m.group(0).lower()], text)


def clean_text(raw_text):
    txt = str(raw_text).lower()
    txt = re.sub(r"https?://\S+|www\.\S+", "", txt)
    txt = re.sub(r"@\w+", "", txt)
    txt = expand_contractions(txt)
    txt = re.sub(r"[^a-z\s]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


@st.cache_resource
def load_bert_bundle():
    tok = AutoTokenizer.from_pretrained("distilbert_artifacts")
    model = AutoModelForSequenceClassification.from_pretrained("distilbert_artifacts")
    model.eval()
    return model, tok


st.title("COVID-19 Tweet Sentiment Analysis")
st.write("Sentiment predictions using DistilBERT.")

tweet_input = st.text_area(
    "Enter a tweet or text",
    height=130,
    placeholder="Type your tweet here...",
)

if st.button("Analyze Sentiment"):
    if not tweet_input.strip():
        st.warning("Please enter some text first.")
    else:
        cleaned = clean_text(tweet_input)
        bert_model, bert_tok = load_bert_bundle()
        label_map = {0: "Negative", 1: "Neutral", 2: "Positive"}
        inputs = bert_tok(
            cleaned,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=96,
        )
        with torch.no_grad():
            logits = bert_model(**inputs).logits
            probs = torch.softmax(logits, dim=1).numpy()[0]
        pred_idx = int(np.argmax(probs))
        pred_label = label_map[pred_idx]
        st.success(f"Predicted Sentiment: **{pred_label}**")
        st.json({label_map[i]: round(float(probs[i]), 4) for i in range(len(probs))})