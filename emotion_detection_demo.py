import streamlit as st
from transformers import pipeline

@st.cache_data
def load_model():
    return pipeline("text-classification", model="cardiffnlp/twitter-roberta-base-emotion-multilabel-latest", return_all_scores=True)

emojis = {
    "anger": "😡 Anger",
    "disgust": "🤢 Disgust",
    "sadness": "😢 Sadness",
    "fear": "😨 Fear",
    "pessimism": "😞 Pessimism",
    "anticipation": "🤔 Anticipation",
    "surprise": "😮 Surprise",
    "joy": "😄 Joy",
    "optimism": "😊 Optimism",
    "love": "🥰 Love",
    "trust": "🤝 Trust"
}

def emojify(emotion):
    return emojis.get(emotion, emotion.capitalize())

st.title('Emotion Detection Demo')

pipe = load_model()

text = st.text_input('Enter your text', max_chars=60)
result = pipe(text)

if text and len(result) > 0:
    sorted_by_score = sorted(result[0], key=lambda item: item['score'], reverse=True)
    for item in sorted_by_score:
        st.write(f"{emojify(item['label'])}:\t\t {item['score']*100:.2f}%")

