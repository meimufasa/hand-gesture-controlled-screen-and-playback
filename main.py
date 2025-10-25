# ==================================================================
# 🔒 Privacy Mode — Real-time Gesture-Controlled Pause & Screen-Off
# ==================================================================

# Purpose:
# This script provides a privacy-first gesture control for your workstation.
# When an unwanted person approaches, a simple "Fist" gesture will:
#   1) Pause any active media playback, and
#   2) turn the screen off (or set brightness to 0%).

# When the area is clear, a "Palm" gesture will:
#   1) Restore screen brightness, and
#   2) Resume media playback so you can continue your work.

# NOTE:
# - Lines marked with “# -rem” can be safely removed if
#   you don't want to display the webcam window.
# =========================================================

# ===== Ignore Unnecessary Warnings =====
import warnings
from sklearn.exceptions import InconsistentVersionWarning

# Ignore specific sklearn warnings to keep console clean
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

# ===== Imports =====
import cv2
import mediapipe as mp
import tensorflow as tf
from sleep_awake_screen import turn_screen_on, turn_screen_off, preprocess_hand_landmarks
import joblib
import numpy as np
import pandas as pd

# ===== Load Model and Scaler =====

model = tf.keras.models.load_model('classification.keras')
scaler = joblib.load('scaler.pkl')


screen_off = False # to keep track of screen wake sleep

# ===== Initialize MediaPipe Hand Detection =====
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Configure MediaPipe for single-hand detection with good accuracy
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ===== Start Webcam Feed =====
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break  # stop if webcam fails

    # Flip image horizontally for mirror view (user-friendly)
    frame = cv2.flip(frame, 1)

    # Convert frame to RGB (MediaPipe requires RGB input)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    cv2.rectangle(frame, (10, 10), (250, 80), (50, 50, 50), -1)   # -rem
    cv2.putText(frame, "Gesture:", (20, 50),                      # -rem
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)  # -rem

    # ===== Hand Detection =====
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # Draw landmarks on hand (for visualization)  # -rem
            mp_drawing.draw_landmarks(                      # -rem
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)  # -rem


            landmarks = [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]
            landmarks = np.array(landmarks).flatten()


            flat_cols = [] # Build column names for DataFrame (x1, y1, z1, ..., x21, y21, z21)
            for i in range(1, 22):
                flat_cols.extend([f'x{i}', f'y{i}', f'z{i}'])

            # Convert to DataFrame for preprocessing
            landmarks = pd.DataFrame([landmarks], columns=flat_cols)

            # Apply preprocessing (custom normalization, etc.)
            landmarks = preprocess_hand_landmarks(landmarks)

            # Apply trained feature scaler
            landmarks = scaler.transform(landmarks)

            # ===== Model Prediction =====
            prediction = model.predict(landmarks, verbose=0)

            # Handle binary classification (sigmoid output)
            if prediction.shape[1] == 1:
                gesture = 'Palm' if prediction[0][0] > 0.5 else 'Fist'

                if gesture == 'Fist' and not screen_off:
                    screen_off = True
                    turn_screen_off()

                elif gesture == 'Palm' and screen_off:
                    screen_off = False
                    turn_screen_on()

                # Display current gesture on frame  # -rem
                cv2.putText(frame, gesture, (150, 50),                    # -rem
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)  # -rem

    # Display webcam feed (remove if not needed)  # -rem
    cv2.imshow("Realtime Gesture Recognition", frame)  # -rem

    # Press 'q' to quit loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ===== Cleanup =====
cap.release()
cv2.destroyAllWindows()
