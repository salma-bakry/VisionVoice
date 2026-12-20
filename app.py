from hashlib import sha256

import cv2
import numpy as np
import streamlit as st

from src.preprocessing import preprocess
from src.recognize import load_model, recognize_characters
from src.rebuild_text import rebuild_text
from src.segmentation import segment
from src.speech_audio import synthesize_wav


st.set_page_config(page_title="VisionVoice", page_icon="🎙️", layout="wide")

st.markdown(
    """
    <style>
    .block-container {max-width: 1100px; padding-top: 2rem;}
    .vv-header {
        padding: 1.5rem 1.8rem; border-radius: 18px;
        background: linear-gradient(110deg, #164e63, #2563eb);
        color: white; margin-bottom: 1.5rem;
    }
    .vv-header h1 {margin: 0; font-size: 2.3rem; color: white;}
    .vv-header p {margin: .4rem 0 0; color: #e0f2fe;}
    </style>
    <div class="vv-header">
      <h1>VisionVoice</h1>
      <p>Turn printed English into editable text and a voice note.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    return load_model()


uploaded = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg"],
    help="For best results, use clear, well-spaced printed text.",
)

if uploaded is None:
    for key in ("image_id", "editable_text", "audio_bytes", "audio_text"):
        st.session_state.pop(key, None)
    st.info("Upload an image to get started.")
    st.stop()

file_bytes = uploaded.getvalue()
if not file_bytes:
    st.error("The uploaded file is empty.")
    st.stop()

image = cv2.imdecode(np.frombuffer(file_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
if image is None:
    st.error("Could not read the image.")
    st.stop()

image_id = sha256(file_bytes).hexdigest()
if st.session_state.get("image_id") != image_id:
    st.session_state["image_id"] = image_id
    st.session_state.pop("editable_text", None)
    st.session_state.pop("audio_bytes", None)
    st.session_state.pop("audio_text", None)

left, right = st.columns([1, 1.2], gap="large")

with left:
    st.subheader("1 · Image")
    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Uploaded image")
    if st.button("Recognize text", type="primary", use_container_width=True):
        with st.spinner("Recognizing text..."):
            binary = preprocess(image)["deskewed"]
            characters = segment(binary)
            if characters:
                recognized = recognize_characters(characters, get_model())
                st.session_state["editable_text"] = rebuild_text(recognized)
            else:
                st.session_state["editable_text"] = ""
                st.warning("No characters were detected. Try a clearer image.")
            st.session_state.pop("audio_bytes", None)
            st.session_state.pop("audio_text", None)

with right:
    st.subheader("2 · Edit text")
    if "editable_text" not in st.session_state:
        st.info("Recognize the image to see the text here.")
    else:
        text = st.text_area(
            "Recognized text",
            key="editable_text",
            height=180,
            help="Correct any mistakes before creating the voice note.",
        )

        st.subheader("3 · Voice note")
        if st.button("Generate voice note", disabled=not text.strip()):
            try:
                with st.spinner("Generating audio..."):
                    audio = synthesize_wav(text)
                st.session_state["audio_bytes"] = audio
                st.session_state["audio_text"] = text
            except (RuntimeError, OSError, ValueError, TimeoutError) as error:
                st.error(f"Could not generate audio: {error}")
            except Exception as error:
                st.error(f"Speech generation failed: {error}")

        if st.session_state.get("audio_text") == text and "audio_bytes" in st.session_state:
            st.audio(st.session_state["audio_bytes"], format="audio/wav")
            st.download_button(
                "Download voice note",
                data=st.session_state["audio_bytes"],
                file_name="visionvoice_note.wav",
                mime="audio/wav",
            )
        elif "audio_bytes" in st.session_state:
            st.caption("Text changed. Generate a new voice note to hear the edits.")
