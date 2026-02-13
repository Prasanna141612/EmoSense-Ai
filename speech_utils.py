import sounddevice as sd
import librosa
import numpy as np
from scipy.io.wavfile import write

def detect_speech_stress():
    fs = 44100
    seconds = 3

    audio = sd.rec(int(seconds * fs), samplerate=fs, channels=1)
    sd.wait()
    write("voice.wav", fs, audio)

    audio_data, sr = librosa.load("voice.wav")
    energy = np.mean(librosa.feature.rms(y=audio_data))

    if energy > 0.05:
        return "High"
    else:
        return "Low"
