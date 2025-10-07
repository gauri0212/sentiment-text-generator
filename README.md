# 🌟 Sentiment-Aligned AI Text Generator

A simple AI app that detects sentiment from a prompt and generates a paragraph aligned with that sentiment using Hugging Face Transformers and Streamlit.

## 🚀 Features
- Automatic sentiment detection (positive / negative / neutral)
- Sentiment-aligned paragraph generation
- Manual sentiment override + adjustable word count
- Download generated text
- Deployable on Streamlit Cloud / Heroku

## 🧠 Models Used
- `distilbert-base-uncased-finetuned-sst-2-english` → sentiment analysis  
- `gpt2` → text generation

## ⚙️ Setup
```bash
git clone https://github.com/<your-username>/sentiment-text-generator.git
cd sentiment-text-generator
pip install -r requirements.txt
streamlit run app.py
