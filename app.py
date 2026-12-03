"""
Streamlit web app:  streamlit run app.py
Real-time Sign Language -> Text -> Translation -> Speech
"""
import io
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import config
import utils

st.set_page_config(page_title="Sign Language to Speech", page_icon="🤟", layout="wide")


# ------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner="Loading model...")
def load_predictor():
    return utils.SignPredictor()


def translate(text, lang_code):
    if not text or lang_code == "en":
        return text
    try:
        from deep_translator import GoogleTranslator
        return GoogleTranslator(source="en", target=lang_code).translate(text)
    except Exception as e:  # no internet etc.
        return f"[translation unavailable: {e}]"


def make_speech(text, lang_code):
    try:
        from gtts import gTTS
        buf = io.BytesIO()
        gTTS(text=text, lang=lang_code).write_to_fp(buf)
        return buf.getvalue()
    except Exception as e:
        st.sidebar.error(f"Voice needs internet: {e}")
        return None


def play_audio(placeholder, audio_bytes):
    with placeholder:
        try:
            st.audio(audio_bytes, format="audio/mp3", autoplay=True)
        except TypeError:  # very old Streamlit without autoplay
            st.audio(audio_bytes, format="audio/mp3")


if "sentence" not in st.session_state:
    st.session_state.sentence = []

# ------------------------------------------------------------------ model check
if not (config.MODEL_PATH.exists() and config.LABELS_PATH.exists()):
    st.title("🤟 Sign Language → Speech")
    st.error("No trained model found. Run `python collect_data.py` and then `python train_model.py` first.")
    st.stop()
predictor = load_predictor()

# ------------------------------------------------------------------ sidebar
st.sidebar.title("Settings")
language_name = st.sidebar.selectbox("Output language", list(config.LANGUAGES), index=0)
lang = config.LANGUAGES[language_name]
min_conf = st.sidebar.slider("Confidence needed", 0.50, 0.99, 0.80, 0.01)
window = st.sidebar.slider("Hold steadiness (frames)", 6, 30, 12)
mode = st.sidebar.radio("Camera mode", ["Live webcam (this laptop)", "Snapshot (works online / phone)"])
cam_index = st.sidebar.number_input("Camera index", 0, 5, config.CAMERA_INDEX)
st.sidebar.divider()
speak_clicked = st.sidebar.button("🔊 Speak sentence")
back_clicked = st.sidebar.button("⌫ Delete last word")
clear_clicked = st.sidebar.button("🗑 Clear sentence")

if back_clicked and st.session_state.sentence:
    st.session_state.sentence.pop()
if clear_clicked:
    st.session_state.sentence = []

tab_live, tab_perf, tab_about = st.tabs(["🎥 Translator", "📊 Model performance", "ℹ️ About"])

# ------------------------------------------------------------------ translator tab
with tab_live:
    st.title("🤟 Real-Time Sign Language → Speech Translation")
    left, right = st.columns([3, 2])
    with right:
        status_ph = st.empty()
        st.markdown("**Sentence (English)**")
        sentence_ph = st.empty()
        st.markdown(f"**Translated ({language_name})**")
        translated_ph = st.empty()
        audio_ph = st.empty()
        probs_ph = st.empty()

    def refresh_text():
        text = " ".join(st.session_state.sentence)
        sentence_ph.info(text or "Show a sign inside the green box...")
        translated_ph.success(translate(text, lang) if text else "—")
        return text

    text_now = refresh_text()

    if speak_clicked:
        if text_now:
            audio = make_speech(translate(text_now, lang), lang)
            if audio:
                play_audio(audio_ph, audio)
        else:
            st.sidebar.warning("The sentence is empty.")

    # ---------------- LIVE MODE
    if mode.startswith("Live"):
        with left:
            run = st.toggle("▶ Start camera", key="run_cam")
            video_ph = st.empty()
        if run:
            cap = utils.open_camera(int(cam_index))
            if cap is None:
                st.error("Could not open the webcam. Close other apps using it or change the camera index.")
            else:
                stabiliser = utils.WordStabiliser(window=window, min_conf=min_conf)
                n_frames = 0
                try:
                    while True:
                        frame = utils.read_frame(cap)
                        if frame is None:
                            break
                        label, conf, probs = predictor.predict(utils.crop_roi(frame))
                        word = stabiliser.update(label, conf)
                        if word:
                            st.session_state.sentence.append(config.SIGNS.get(word, (word, ""))[0])
                            refresh_text()
                        shown = utils.draw_roi(frame.copy())
                        cv2.putText(shown, f"{label} {conf * 100:.0f}%", (10, 35),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                        video_ph.image(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB), channels="RGB",
                                       output_format="JPEG")
                        status_ph.metric("Detected sign", label, f"{conf * 100:.0f}% confidence")
                        n_frames += 1
                        if n_frames % 4 == 0:  # live view of every sign's probability
                            probs_ph.bar_chart(pd.DataFrame({"probability": probs}, index=predictor.labels))
                        time.sleep(0.01)
                finally:
                    cap.release()

    # ---------------- SNAPSHOT MODE
    else:
        with left:
            st.caption("Hold your sign in the middle of the picture, then take a photo.")
            mirror = st.checkbox("Mirror the photo (recommended)", value=True)
            shot = st.camera_input("Camera")
        if shot is not None:
            img = cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            if mirror:
                img = cv2.flip(img, 1)
            label, conf, probs = predictor.predict(utils.center_square(img))
            with right:
                st.metric("Detected sign", label, f"{conf * 100:.0f}% confidence")
                chart = pd.DataFrame({"probability": probs}, index=predictor.labels)
                st.bar_chart(chart)
                if label != "NOTHING" and st.button("➕ Add to sentence"):
                    st.session_state.sentence.append(config.SIGNS.get(label, (label, ""))[0])
                    st.rerun()

# ------------------------------------------------------------------ performance tab
with tab_perf:
    st.header("Training results")
    if config.REPORT_CSV.exists():
        report = pd.read_csv(config.REPORT_CSV, index_col=0)
        if "accuracy" in report.index:
            st.metric("Test accuracy", f"{report.loc['accuracy', 'precision'] * 100:.2f}%")
        st.subheader("Per-sign precision / recall / F1")
        st.dataframe(report.round(3))
    if config.HISTORY_CSV.exists():
        st.subheader("Learning curves")
        hist = pd.read_csv(config.HISTORY_CSV, index_col=0)
        c1, c2 = st.columns(2)
        c1.line_chart(hist[["accuracy", "val_accuracy"]])
        c2.line_chart(hist[["loss", "val_loss"]])
    if config.CONFUSION_PNG.exists():
        st.subheader("Confusion matrix")
        st.image(str(config.CONFUSION_PNG))
    if config.DATASET_CSV.exists():
        st.subheader("Dataset size")
        st.bar_chart(pd.read_csv(config.DATASET_CSV)["label"].value_counts())

# ------------------------------------------------------------------ about tab
with tab_about:
    st.header("How it works")
    st.markdown(
        """
1. **OpenCV** captures webcam frames and crops the hand box.
2. The crop is converted to a 64×64 blurred grayscale image.
3. A **TensorFlow/Keras CNN** classifies the hand pose.
4. A stabiliser accepts a sign only when it is held steadily (removes flicker).
5. Words form a sentence, **deep-translator** translates it and **gTTS** speaks it.
6. **pandas** manages the dataset index and the training reports.
        """
    )
    st.subheader("Signs this model knows")
    st.dataframe(pd.DataFrame(
        [{"Sign": k, "Spoken as": v[0], "How to make it": v[1]} for k, v in config.SIGNS.items()]),
        hide_index=True)
