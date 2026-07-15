import streamlit as st
import numpy as np
from tensorflow import keras
from sentence_transformers import SentenceTransformer
from preprocess import preprocess_text

@st.cache_resource
def load_models():
    mlp = keras.models.load_model("ai_text_detector_v2.keras")
    sbert = SentenceTransformer('all-MiniLM-L6-v2')
    return mlp, sbert

mlp, sbert = load_models()

st.set_page_config(page_title="AI Text Detector", page_icon="🕵️", layout="centered")
st.title("🕵️ AI Text Detector")
st.write("Paste any text below to check whether it's Human-written or AI-generated.")
st.info("⚠️ This model is trained across diverse text types (essays, reviews, casual writing) and achieves ~78% accuracy — a hard, realistic task since AI-vs-human writing patterns vary a lot by genre. Very short inputs (under ~15-20 words) may be less reliable.")

st.write("**Try an example:**")
col1, col2 = st.columns(2)

example_human = "I remember the first time I rode a bicycle without training wheels. My dad let go and I wobbled, screamed, and somehow stayed up for ten whole seconds before crashing into the hedge."
example_ai = "The implementation of artificial intelligence in modern healthcare systems has led to significant improvements in diagnostic accuracy, patient outcomes, and operational efficiency across multiple domains."

if "text_input" not in st.session_state:
    st.session_state.text_input = ""

with col1:
    if st.button("📝 Human example"):
        st.session_state.text_input = example_human
with col2:
    if st.button("🤖 AI example"):
        st.session_state.text_input = example_ai

user_text = st.text_area("Enter text:", value=st.session_state.text_input, height=200)

if st.button("Analyze", type="primary"):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    elif len(user_text.split()) < 15:
        st.warning("⚠️ Text is quite short — predictions may be less reliable. Try a longer passage for best results.")
    else:
        cleaned = preprocess_text(user_text)
        embedding = sbert.encode([cleaned])
        prob = mlp.predict(embedding)[0][0]

        st.divider()

        if prob > 0.5:
            confidence = prob * 100
            st.error(f"🤖 **AI-generated** — {confidence:.1f}% confidence")
        else:
            confidence = (1 - prob) * 100
            st.success(f"🙋 **Human-written** — {confidence:.1f}% confidence")

        st.write("Confidence level:")
        st.progress(float(confidence) / 100)