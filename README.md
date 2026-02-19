# vision-control

A Python desktop app that lets you control your Mac using real-time hand gestures through your webcam.

- **Base Gestures:** Uses a pre-trained Keras model to recognize 14 default gestures right out of the box (like point, open palm, fist, peace sign).
- **Custom Gestures:** You can record your own gestures on the fly. The app takes 300 frames of your hand landmarks, saves the data, and trains a Random Forest model locally in a few seconds.
- **App-Specific Bindings:** You can bind a gesture to do one thing globally, or set it to do specific actions depending on what app is open (e.g., closing a tab in Chrome vs. muting in Zoom).
- **Mini Mode:** A floating, pinned widget so you don't have to keep the giant video feed open while you're actually trying to use your computer.
- **Gesture Management:** Full UI to add, edit, or delete your custom gestures. It automatically cleans up the CSV and retrains the model in the background when you delete something.

## Tech Stack

- **Computer Vision:** OpenCV, MediaPipe
- **Machine Learning:** TensorFlow/Keras, Scikit-Learn (Random Forest)
- **Data Processing:** NumPy, Pandas
- **UI:** CustomTkinter
- **OS Integration:** AppKit (macOS)
