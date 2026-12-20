import cv2
import numpy as np
import streamlit as st
import subprocess
import sys

from pathlib import Path
from hashlib import sha256

from src.preprocessing import preprocess
from src.segmentation import segment
from src.recognize import load_model, recognize_characters
from src.rebuild_text import rebuild_text


# Page settings
st.set_page_config(
    page_title="VisionVoice",
    layout="wide"
)

st.title("VisionVoice")
st.write("Convert printed English images into text and speech.")


# Load the trained model once
@st.cache_resource
def get_model():
    return load_model()


# Image upload
uploaded = st.file_uploader(
    "Upload an image",
    type=["png", "jpg", "jpeg"]
)

if uploaded is not None:

    file_bytes = uploaded.getvalue()

    data = np.frombuffer(file_bytes, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        st.error("Could not read the image.")
        st.stop()

    # Clear previous results when the image changes
    image_id = sha256(file_bytes).hexdigest()

    if st.session_state.get("image_id") != image_id:
        st.session_state["image_id"] = image_id
        st.session_state.pop("results", None)
        st.session_state.pop("editable_text", None)

    st.image(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        caption="Original image"
    )

    # Run recognition
    if st.button("Recognize text"):

        with st.spinner("Processing image..."):

            processed = preprocess(image)
            binary = processed["deskewed"]

            characters = segment(binary)

            if characters:
                recognized = recognize_characters(
                    characters, get_model()
                )
                text = rebuild_text(recognized)
            else:
                text = ""

            # Draw character boxes
            boxed = cv2.cvtColor(
                binary, cv2.COLOR_GRAY2RGB
            )

            for item in characters:

                x, y, w, h = item["box"]

                cv2.rectangle(
                    boxed,
                    (x, y),
                    (x + w, y + h),
                    (0, 180, 0),
                    2
                )

            # Save results between Streamlit clicks
            st.session_state["results"] = {
                "binary": binary,
                "boxed": boxed,
                "characters": characters
            }

            st.session_state["editable_text"] = text

    # Display results
    if "results" in st.session_state:

        results = st.session_state["results"]
        characters = results["characters"]

        st.image(
            results["binary"],
            caption="Preprocessed image"
        )

        st.image(
            results["boxed"],
            caption="Character segmentation"
        )

        # Individual character crops
        st.subheader("Individual character crops")

        st.write("Characters detected:", len(characters))

        for start in range(0, len(characters), 8):

            columns = st.columns(8)

            for offset, (col, item) in enumerate(
                zip(columns, characters[start:start + 8])
            ):

                col.image(
                    item["crop"],
                    caption=f"Crop {start + offset + 1}"
                )

        # Recognized text
        text = st.text_area(
            "Recognized text",
            key="editable_text",
            height=150
        )

        # Text-to-speech
        if st.button("Speak text"):

            if text.strip():

                result = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "from src.speech import speak_text; "
                        "import sys; "
                        "speak_text(sys.stdin.buffer.read().decode('utf-8'))"
                    ],
                    input=text.encode("utf-8"),
                    capture_output=True,
                    cwd=Path(__file__).resolve().parent
                )

                if result.returncode != 0:
                    st.error(
                        result.stderr.decode(
                            "utf-8", errors="replace"
                        ) or "Speech failed."
                    )

            else:
                st.warning("There is no text to speak.")