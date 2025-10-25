# 👁️‍🗨️ Computer Vision Hand Gesture Recognition — Privacy Mode Controller 🔒

A real-time **Computer Vision** project that uses **Hand Gesture Recognition** to protect your privacy.  
When someone approaches, make a ✊ **Fist** — the system automatically **pauses any playing media** and **dims your screen to zero brightness**.  
When you’re alone again, show an ✋ **Open Palm** — it **restores brightness** and **resumes your work or media** instantly.

---

## 🎯 Project Purpose
This project demonstrates how computer vision and deep learning can enhance **personal privacy** in daily computing.  
It provides a **hands-free privacy mode**, allowing users to control screen visibility and playback using only simple hand gestures detected via webcam.

---

## 🚀 Features
- 🖐️ Real-time hand gesture detection (Palm vs Fist)
- 🤖 Built using **MediaPipe**, **OpenCV**, and **TensorFlow**
- 💡 Automatically turns the screen off/on using `screen_brightness_control`
- 🎵 Pauses/resumes media playback automatically
- ⚙️ Scalable for adding more gesture-based controls (e.g., volume, window switch)

---

## 🧩 Project Structure
| File | Description |
|------|--------------|
| `main.py` | Main program — runs gesture recognition and controls the screen |
| `sleep_awake_screen.py` | Helper functions for brightness control and preprocessing |
| `classification.keras` | Trained TensorFlow model for gesture classification |
| `scaler.pkl` | Scaler used to normalize hand landmark data |
| `requirements.txt` | Python dependencies required to run the project |

---

## 🧰 Installation & Setup

1. **Clone this repository**
   ```bash
   git clone https://github.com/meimufasa/hand-gesture-controlled-screen-and-playback.git
   cd privacy-mode-gesture
