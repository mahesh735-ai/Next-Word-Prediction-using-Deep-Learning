"""Streamlit app for next word prediction. Run: streamlit run app.py"""
import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf

from text_utils import clean_text, generate_text, next_word_probs

HERE = Path(__file__).parent

st.set_page_config(page_title="Next Word Predictor", page_icon="✍️")


@st.cache_resource          # load the model only once
def load_assets():
    model = tf.keras.models.load_model(HERE / "model.keras")
    vocab = json.loads((HERE / "vocab.json").read_text())
    id_to_word = vocab["id_to_word"]
    word_to_id = {w: i for i, w in enumerate(id_to_word)}
    return model, word_to_id, id_to_word, vocab["max_len"], vocab["model_name"]


model, word_to_id, id_to_word, max_len, model_name = load_assets()

st.title("✍️ Next Word Predictor")
st.caption(f"{model_name} model trained on English quotes")

text = st.text_input("Type the start of a sentence", "life is")

with st.sidebar:
    st.header("Generation settings")
    n_words = st.slider("Words to generate", 1, 30, 10)
    temperature = st.slider("Creativity (temperature)", 0.2, 1.5, 0.8, 0.1)
    top_k = st.slider("Top-k choices", 1, 50, 10)

if not clean_text(text):
    st.warning("Please type at least one English word.")
    st.stop()

unknown = [w for w in clean_text(text) if w not in word_to_id]
if unknown:
    st.info("Words the model does not know: " + ", ".join(unknown))

st.subheader("Top 5 suggestions")
probs = next_word_probs(model, text, word_to_id, max_len)
for i in np.argsort(probs)[::-1][:5]:
    st.progress(float(probs[i]), text=f"{id_to_word[i]} ({probs[i]:.1%})")

if st.button("Generate sentence", type="primary"):
    st.success(generate_text(model, text, n_words, word_to_id, id_to_word,
                             max_len, temperature, top_k))
