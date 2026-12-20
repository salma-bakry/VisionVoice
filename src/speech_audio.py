"""Create a playable WAV using the Windows installed speech voice."""

import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path


def synthesize_wav(text: str) -> bytes:
    text = text.strip()
    if not text:
        raise ValueError("Enter some text first.")
    if os.name != "nt":
        raise RuntimeError("This speech option requires Windows.")

    # The text is passed on stdin, so it is never interpreted as code.
    script = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = New-Object System.Text.UTF8Encoding($false)
Add-Type -AssemblyName System.Speech
$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $text = [Console]::In.ReadToEnd()
    $speaker.Rate = 0
    $speaker.SetOutputToWaveFile($env:VISIONVOICE_WAV_PATH)
    $speaker.Speak($text)
} finally {
    $speaker.Dispose()
}
"""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "speech.wav"
        env = os.environ.copy()
        env["VISIONVOICE_WAV_PATH"] = str(path)
        result = subprocess.run(
            [shutil.which("pwsh") or "powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            input=text.encode("utf-8"),
            capture_output=True,
            env=env,
            timeout=120,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf-8", errors="replace") or "Speech generation failed.")
        with wave.open(str(path), "rb") as audio:
            if audio.getnframes() == 0:
                raise RuntimeError("The speech engine produced empty audio.")
        return path.read_bytes()
