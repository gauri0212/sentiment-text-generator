import streamlit as st
from sentiment_and_generate import detect_sentiment, generate_sentiment_aligned_text

st.set_page_config(page_title="AI Sentiment Text Generator", layout="centered")

st.title("🧠 AI Text Generator — Sentiment-Aligned")
st.markdown(
    "Enter a prompt, and the app will detect its sentiment (positive, negative, or neutral) "
    "then generate a paragraph matching that mood."
)

with st.form(key="input_form"):
    prompt = st.text_area("Enter your prompt:", height=150)
    col1, col2 = st.columns(2)
    with col1:
        sentiment_override = st.selectbox(
            "Manual sentiment (optional)", ["Auto-detect", "positive", "negative", "neutral"]
        )
    with col2:
        word_count = st.slider("Target word count", 30, 400, 120, 10)
    submitted = st.form_submit_button("✨ Generate")

if submitted:
    if not prompt.strip():
        st.error("Please enter a prompt first.")
    else:
        with st.spinner("Detecting sentiment..."):
            result = detect_sentiment(prompt)
            st.success(f"Detected sentiment: **{result['label']}** (score {result['score']:.3f})")

        final_sentiment = (
            sentiment_override if sentiment_override != "Auto-detect" else result["label"]
        )

        with st.spinner("Generating text... (first time may take longer)"):
            output = generate_sentiment_aligned_text(
                prompt, final_sentiment, max_words=word_count, max_tokens=word_count * 2
            )

        st.subheader("📝 Generated Paragraph")
        st.write(output)
        st.download_button("Download Output", output, "generated_paragraph.txt")

st.markdown("---")
st.markdown(
    "**About this app:** Built using Hugging Face Transformers and Streamlit. "
    "Models: `distilbert-base-uncased-finetuned-sst-2-english` for sentiment, `gpt2` for text generation."
)
