from transformers import pipeline

_sentiment_pipeline = None
_generation_pipeline = None

def get_sentiment_pipeline():
    global _sentiment_pipeline
    if _sentiment_pipeline is None:
        _sentiment_pipeline = pipeline("sentiment-analysis")
    return _sentiment_pipeline

def get_generation_pipeline():
    global _generation_pipeline
    if _generation_pipeline is None:
        _generation_pipeline = pipeline("text-generation", model="gpt2", device=-1)
    return _generation_pipeline

def detect_sentiment(prompt):
    pipe = get_sentiment_pipeline()
    res = pipe(prompt)
    label = res[0]["label"].lower()
    score = res[0]["score"]
    if 0.45 < score < 0.55:
        sentiment = "neutral"
    else:
        sentiment = "positive" if "pos" in label else "negative"
    return {"label": sentiment, "score": score}

def generate_sentiment_aligned_text(prompt, sentiment, max_words=120, max_tokens=200):
    gen = get_generation_pipeline()
    instruction = (
        f"Write a {sentiment} paragraph of about {max_words} words about '{prompt}'. "
        f"The tone should be clearly {sentiment} and coherent."
    )
    out = gen(
        instruction,
        max_length=max_tokens,
        do_sample=True,
        temperature=0.8,
        top_k=50,
        top_p=0.95,
    )
    text = out[0]["generated_text"]
    words = text.split()
    return " ".join(words[:max_words]) + "..."
