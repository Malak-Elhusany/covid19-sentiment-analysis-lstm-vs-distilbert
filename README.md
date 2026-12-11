# COVID-19 Sentiment Analysis (Bi-LSTM vs. DistilBERT)

An NLP sentiment analysis project comparing a **Bidirectional LSTM** model (TensorFlow/Keras) and a fine-tuned **DistilBERT** model (PyTorch/Transformers) on COVID-19 text data, with an interactive **Streamlit** web interface.

## Model Performance
- **DistilBERT:** ~0.88 accuracy
- **Bidirectional LSTM:** ~0.83 accuracy

## Repository Contents
- `NLP project.ipynb` — Data preprocessing, training, evaluation, confusion matrices, and model comparison.
- `app.py` — Streamlit web application for sentiment prediction.
- `requirements.txt` — Python libraries required for the project.

## Running Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
