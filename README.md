# Noise Suppression using CNN and Raspberry Pi

This project demonstrates a **real-time noise suppression system** using a **Convolutional Neural Network (CNN)** deployed on a **Raspberry Pi** (or any laptop with a microphone).  
When a noisy sound is played, the system captures it via microphone, processes it through the trained CNN, and outputs a cleaner, denoised version of the audio.

---

## 🔧 How It Works
1. **Audio Capture:** Microphone records incoming sound (Raspberry Pi / laptop mic).  
2. **Feature Extraction:** Convert audio into spectrograms (using Librosa).  
3. **Noise Suppression Model:** A CNN trained on noisy vs. clean audio pairs predicts the cleaned audio.  
4. **Audio Output:** The denoised audio is played back in real-time.  

---

## 🛠️ Tech Stack
- **Hardware:** Raspberry Pi (tested) or standard laptop with mic  
- **Libraries:** TensorFlow/Keras, NumPy, Librosa, Sounddevice, SpeechBrain  
- **Model:** CNN for supervised denoising  

---

## 📂 Project Structure
```
.
├── model/                # Pre-trained CNN model
├── src/main.py           # Entry point: record → denoise → play
├── requirements.txt      # Dependencies
├── README.md             # Documentation
```

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/noise-suppression-cnn.git
cd noise-suppression-cnn
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Add Your Model
Place your trained model file inside the `model/` folder and name it:
```
final_noise_classifier.keras
```

### 4. Run the Project
```bash
python src/main.py
```

---

## 📌 Notes
- The CNN model can be trained on noisy/clean audio datasets (e.g., VoiceBank+DEMAND).  
- For demo purposes, you can include a **pre-trained model** in `model/` or provide a sample training script.  
- If Raspberry Pi is unavailable, the system works on a normal laptop with a microphone.  

---

## 📜 License
This project is licensed under the MIT License.
