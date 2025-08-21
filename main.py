import sounddevice as sd
from scipy.io.wavfile import write
import numpy as np
import librosa
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import torch
from speechbrain.pretrained import SpectralMaskEnhancement
import os

# ====== CONFIG ======
SAMPLE_RATE = 22050
DURATION = 4  # seconds
AUDIO_FILE = "recorded_audio.wav"
MODEL_PATH = os.path.join("model", "final_noise_classifier.keras")

TOO_LOUD_LABELS = ['car_horn', 'drilling', 'gun_shot', 'jackhammer', 'siren']
LABELS = ['air_conditioner', 'car_horn', 'children_playing', 'dog_bark', 'drilling',
          'engine_idling', 'gun_shot', 'jackhammer', 'siren', 'street_music']

# ====== STEP 1: Record Audio ======
print("🎙 Recording will start in 2 seconds...")
sd.sleep(2000)
print("🎙 Recording started...")
recording = sd.rec(int(SAMPLE_RATE * DURATION), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
sd.wait()
print("✅ Recording complete.")

# Save to WAV
write(AUDIO_FILE, SAMPLE_RATE, recording)
print(f"💾 Audio saved as '{AUDIO_FILE}'")

# ====== STEP 2: Load Audio and Classify ======
model = load_model(MODEL_PATH)
audio, sr = librosa.load(AUDIO_FILE, sr=SAMPLE_RATE)

# Optional: RMS Loudness
rms = np.sqrt(np.mean(audio**2))
print(f"RMS loudness of recording: {rms:.5f}")

# Extract MFCC and classify
mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
mfcc_mean = np.mean(mfcc.T, axis=0).reshape(1, 40)
prediction = model.predict(mfcc_mean)
print("Prediction probabilities:", prediction)

predicted_class = np.argmax(prediction)
predicted_label = LABELS[predicted_class]
print(f"🔍 Detected sound: {predicted_label}")

# ====== STEP 3: Deep Noise Suppression (if needed) ======
enhancer = SpectralMaskEnhancement.from_hparams(
    source="speechbrain/metricgan-plus-voicebank",
    savedir=None
)

if predicted_label in TOO_LOUD_LABELS:
    print("🚨 Noise level too high. Applying deep noise suppression...")

    signal = torch.tensor(audio).unsqueeze(0)  # shape: [1, time]
    lengths = torch.tensor([1.0])  # full-length signal

    enhanced = enhancer.enhance_batch(signal, lengths)
    reduced_audio = enhanced.squeeze().numpy()
    reduced_audio = reduced_audio / np.max(np.abs(reduced_audio))  # normalize
else:
    print("✅ Noise level OK. No suppression applied.")
    reduced_audio = audio

# ====== STEP 4: Play Both Audios ======
print("\n▶ Playing Original Audio...")
sd.play(audio, sr)
sd.sleep(int(len(audio) / sr * 1000))

print("▶ Playing Filtered Audio...")
sd.play(reduced_audio, sr)
sd.sleep(int(len(reduced_audio) / sr * 1000))

# ====== STEP 5: Plot Waveforms ======
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.title("Original Audio")
plt.plot(audio)
plt.subplot(1, 2, 2)
plt.title("Filtered Audio")
plt.plot(reduced_audio)
plt.tight_layout()
plt.show()
