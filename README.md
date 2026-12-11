# COVID-19 Tweet Sentiment Analysis (Bi-LSTM vs. DistilBERT)

An end-to-end Natural Language Processing (NLP) project comparing a **Bidirectional LSTM** model and a fine-tuned **DistilBERT** transformer model for classifying COVID-19 tweet sentiment (**Negative**, **Neutral**, **Positive**), complete with an interactive **Streamlit** web application.

## Project Overview

- **Task:** Multi-class sentiment classification on COVID-19 tweets (`Negative`, `Neutral`, `Positive`).
- **Models Explored:**
  - **Bidirectional LSTM:** Sequence modeling using tokenization and padded sequences.
  - **DistilBERT:** Fine-tuned transformer model (`AutoModelForSequenceClassification` + `AutoTokenizer`) using PyTorch.
- **Interactive App (`app.py`):** Streamlit web interface for entering custom text, cleaning/preprocessing input, running sentiment inference, and viewing class probabilities.

## Repository Contents

- `NLP project.ipynb` — Data exploration, text preprocessing, model training, evaluation, and comparison between Bi-LSTM and DistilBERT.
- `app.py` — Streamlit application for live sentiment prediction.
- `requirements.txt` — Python dependencies for the project.
- `covid app.png` — Screenshot of the running Streamlit sentiment analysis interface and prediction output.
- `README.md` — Project documentation.

## App Preview

![COVID-19 Sentiment Analysis App](covid%20app.png)

## How to Run Locally

1. Clone the repository:
   ```bash
   git clone [https://github.com/Malak-Elhusany/covid19-sentiment-analysis-lstm-vs-distilbert.git](https://github.com/Malak-Elhusany/covid19-sentiment-analysis-lstm-vs-distilbert.git)
   cd covid19-sentiment-analysis-lstm-vs-distilbert

pip install -r requirements.txt
streamlit run app.py
