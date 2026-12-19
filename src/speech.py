import pyttsx3


def speak_text(text):
    if not text.strip():
        print("No text to speak.")
        return

    engine = pyttsx3.init()

    engine.setProperty("rate", 150)
    engine.setProperty("volume", 1.0)

    engine.say(text)
    engine.runAndWait()
    engine.stop()


if __name__ == "__main__":
    speak_text("Hello, welcome to Vision Voice.")