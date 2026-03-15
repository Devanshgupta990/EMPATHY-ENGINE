import streamlit as st
from transformers import pipeline
import pyttsx3
import base64


# ---------- BACKGROUND IMAGE FUNCTION ----------

def add_bg_from_local(image_file):
    with open(image_file, "rb") as image:
        encoded = base64.b64encode(image.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}

        .title {{
            text-align:center;
            color:black;
            font-size:50px;
            font-weight:bold;
        }}

        </style>
        """,
        unsafe_allow_html=True
    )


add_bg_from_local("wallpaperimg.png")


# ---------- LOAD EMOTION MODEL ----------

@st.cache_resource
def load_model():
    return pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=1
    )


emotion_model = load_model()


# ---------- EMOTION DETECTION ----------

def detect_emotion(text):

    result = emotion_model(text, truncation=True)[0][0]["label"]

    if result in ["anger", "sadness", "fear"]:
        return "Frustrated"

    elif result == "joy":
        return "Happy"

    else:
        return "Neutral"


# ---------- VOICE GENERATION ----------

def generate_audio(text, emotion):

    engine = pyttsx3.init()

    if emotion == "Happy":
        engine.setProperty("rate", 200)
        engine.setProperty("volume", 1.0)

    elif emotion == "Frustrated":
        engine.setProperty("rate", 120)
        engine.setProperty("volume", 0.8)

    else:
        engine.setProperty("rate", 150)
        engine.setProperty("volume", 0.9)

    output_file = "output.wav"

    engine.save_to_file(text, output_file)
    engine.runAndWait()

    return output_file


# ---------- UI ----------

st.markdown('<p class="title">Empathy Engine – Emotional AI Voice</p>', unsafe_allow_html=True)

st.write(
"This system detects emotion from text and generates expressive human-like speech."
)

text = st.text_area("Enter your text")


if st.button("Generate Voice"):

    if text.strip() == "":
        st.warning("Please enter some text.")

    else:

        emotion = detect_emotion(text)

        st.subheader("Detected Emotion")
        st.success(emotion)

        audio_file = generate_audio(text, emotion)

        st.subheader("Generated Audio")
        st.audio(audio_file)