import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt
import google.generativeai as genai
import random
import time
from gtts import gTTS
import tempfile
import os
from pathlib import Path

# ================= PROJECT PATH =================
BASE_DIR = Path(__file__).resolve().parent
MUSIC_DIR = BASE_DIR / "music"

# ================= PAGE =================
st.set_page_config(page_title="💙 EmoSense AI", layout="centered")
st.title("💙 EmoSense AI")
st.caption("Scan → Detect Emotion → Stress → Advice → Speech & Music")

# ================= GEMINI =================
genai.configure(api_key="YOUR_API_KEY_HERE")
model = genai.GenerativeModel("models/gemini-1.5-flash")

# ================= UI =================
language = st.selectbox("🌐 Select Language", ["English", "Hindi", "Telugu"])
scan_button = st.button("📸 START SCAN")

# ================= AI ADVICE =================
def ai_advice(emotion, stress, lang):
    try:
        prompt = f"""
        Emotion: {emotion}
        Stress Level: {stress}%
        Give short, friendly mental health advice in {lang}.
        """
        response = model.generate_content(prompt)
        return response.text.strip()
    except:
        fallback = {
            "English": {
                "Happy": "You look happy and relaxed. Keep smiling and stay positive.",
                "Neutral": "You seem calm and balanced. Maintain this positive state.",
                "Mild Stress": "You seem slightly stressed. Take a short break and relax.",
                "Sad": "You look stressed. Take deep breaths and try to calm yourself."
            },
            "Hindi": {
                "Happy": "आप खुश और आराम महसूस कर रहे हैं। मुस्कुराते रहें और सकारात्मक रहें।",
                "Neutral": "आप संतुलित और शांत दिख रहे हैं। इस स्थिति को बनाए रखें।",
                "Mild Stress": "आप थोड़े तनाव में हैं। थोड़ी देर आराम करें।",
                "Sad": "आप तनाव में दिख रहे हैं। गहरी सांस लें और शांत होने की कोशिश करें।"
            },
            "Telugu": {
                "Happy": "మీరు సంతోషంగా మరియు రిలాక్స్‌గా ఉన్నారు. చిరునవ్వు కొనసాగించండి మరియు సానుకూలంగా ఉండండి.",
                "Neutral": "మీరు ప్రశాంతంగా మరియు సమతుల్యంగా ఉన్నారు. ఈ స్థితిని నిలుపుకోండి.",
                "Mild Stress": "మీరు కొంత ఒత్తిడిలో ఉన్నారు. చిన్న విరామం తీసుకోండి.",
                "Sad": "మీరు ఒత్తిడిలో ఉన్నట్లుగా కనిపిస్తున్నారు. లోతుగా శ్వాస తీసుకోండి మరియు శాంతంగా ఉండడానికి ప్రయత్నించండి."
            }
        }
        return fallback.get(lang, fallback["English"]).get(emotion, "Take care of yourself!")

# ================= FACE DETECTION =================
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ================= EMOTION SIMULATION =================
def detect_emotion(face_gray):
    brightness = np.mean(face_gray)
    if brightness > 125:
        return random.choice([("Happy", 20, "green"), ("Neutral", 35, "green")])
    elif 105 <= brightness <= 125:
        return random.choice([("Neutral", 35, "green"), ("Mild Stress", 55, "orange")])
    elif 90 <= brightness < 105:
        return random.choice([("Mild Stress", 55, "orange"), ("Sad", 80, "red")])
    else:
        return random.choice([("Sad", 80, "red"), ("Mild Stress", 55, "orange")])

# ================= LABELS & EMOJIS =================
emotion_labels = {
    "English": {"Happy":"Happy", "Neutral":"Neutral", "Mild Stress":"Mild Stress", "Sad":"Sad"},
    "Hindi": {"Happy":"खुश", "Neutral":"संतुलित", "Mild Stress":"हल्का तनाव", "Sad":"दुखी"},
    "Telugu": {"Happy":"సంతోషం", "Neutral":"సమతుల్యం", "Mild Stress":"తేలిక ఒత్తిడి", "Sad":"దుఃఖం"}
}

stress_labels = {
    "English": "Stress Level",
    "Hindi": "तनाव स्तर",
    "Telugu": "ఒత్తిడి స్థాయి"
}

emotion_emojis = {"Happy":"😄", "Neutral":"😐", "Mild Stress":"😟", "Sad":"😢"}

# ================= MUSIC FILES =================
music_files = {
    "Happy": str(MUSIC_DIR / "happy_song.mp3"),
    "Neutral": str(MUSIC_DIR / "neutral_song.mp3"),
    "Mild Stress": str(MUSIC_DIR / "calm_song.mp3"),
    "Sad": str(MUSIC_DIR / "cheer_up_song.mp3")
}

# ================= TEXT LABELS FOR SPEECH & MUSIC =================
speech_text_labels = {
    "English": "🗣️ Advice Speech:",
    "Hindi": "🗣️ सलाह (Speech):",
    "Telugu": "🗣️ సలహా (Speech):"
}

music_text_labels = {
    "English": "🎵 Mood Music:",
    "Hindi": "🎵 मूड म्यूजिक:",
    "Telugu": "🎵 మూడ్ మ్యూజిక్:"
}

# ================= SCAN LOGIC =================
if scan_button:

    cam = cv2.VideoCapture(0)
    frame_placeholder = st.empty()
    st.info("🔍 Scanning face… Please stay still (~5 sec)")

    emotions_detected = []
    stress_values = []

    start_time = time.time()
    scan_duration = 5

    while time.time() - start_time < scan_duration:
        ret, frame = cam.read()
        if not ret:
            st.warning("Camera not detected")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) > 0:
            x, y, w, h = faces[0]
            face_gray = gray[y:y+h, x:x+w]

            emotion, stress, color = detect_emotion(face_gray)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

            emotions_detected.append((emotion, color))
            stress_values.append(stress)

        frame_placeholder.image(frame, channels="BGR")
        time.sleep(0.05)

    cam.release()

    if len(emotions_detected) == 0:
        st.warning("No face detected. Please try again.")
    else:

        # ===== Dominant emotion =====
        emotion_counts = {}
        for emo, col in emotions_detected:
            emotion_counts[emo] = emotion_counts.get(emo, 0) + 1

        dominant_emotion = max(emotion_counts, key=emotion_counts.get)
        dominant_color = [col for emo, col in emotions_detected if emo == dominant_emotion][0]
        avg_stress = int(np.mean(stress_values))

        display_emotion = emotion_labels[language][dominant_emotion]
        display_stress_label = stress_labels[language]
        display_emoji = emotion_emojis[dominant_emotion]

        # ===== Show Results =====
        st.markdown(f"### 🧠 {display_emotion} {display_emoji}")
        st.markdown(f"### ⚡ {display_stress_label}: **{avg_stress}%**")

        fig, ax = plt.subplots()
        ax.bar([display_stress_label], [avg_stress], color=dominant_color)
        ax.set_ylim(0, 100)
        ax.set_ylabel("%")
        st.pyplot(fig)
        plt.close(fig)

        # ===== AI Advice Speech =====
        advice_text = ai_advice(dominant_emotion, avg_stress, language)

        st.markdown(f"**{speech_text_labels[language]}**")  # Show label above speech
        tts_lang = {"English": "en", "Hindi": "hi", "Telugu": "te"}[language]
        tts = gTTS(text=advice_text, lang=tts_lang)
        tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tts.save(tmp_file.name)
        st.audio(tmp_file.name, format="audio/mp3")

        # ===== Mood Music =====
        st.markdown(f"**{music_text_labels[language]}**")  # Show label above music
        music_path = music_files.get(dominant_emotion)
        if music_path and os.path.exists(music_path):
            st.audio(music_path, format="audio/mp3")
        else:
            st.warning("Music file not found. Please check music folder.")

        st.success("✅ Scan completed! Advice speech and mood music played automatically.")
