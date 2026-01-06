import os

import streamlit as st
from predictive.model import append_custom_phrase, load_or_create_model


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(BASE_DIR, "data", "corpus.txt")
CUSTOM_PATH = os.path.join(BASE_DIR, "data", "custom_phrases.json")


@st.cache_resource
def load_model():
    # Load model from the base corpus and any saved custom phrases
    return load_or_create_model(CORPUS_PATH, CUSTOM_PATH, n=3)


model = load_model()

st.set_page_config(page_title="Predictive Text Generator")
st.title("📱 Predictive Text Generator")
st.write("Type a sentence to get next-word suggestions.")

user_input = st.text_input("Enter text", placeholder="I would like to")

if user_input:
    predictions = model.predict_next(user_input, top_k=5)
    if predictions:
        st.subheader("Suggestions")
        for word, score in predictions:
            st.write(f"👉 **{word}** (score: {score:.3f})")
    else:
        st.info("No predictions available")

st.divider()

st.subheader("➕ Add Custom Sentence")
custom_sentence = st.text_input(
    "Add sentence",
    placeholder="machine learning is amazing"
)

if st.button("Add Sentence"):
    if custom_sentence.strip():
        # Save to JSON file and update the in-memory model
        append_custom_phrase(CUSTOM_PATH, custom_sentence)
        model.train_from_sentences([custom_sentence])
        st.success("Sentence added and model updated!")
    else:
        st.warning("Please enter a sentence")
