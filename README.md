# emotion_model

The part of [Happy.me](https://github.com/DhruvJ2k4/Happy.me-Chatbot) that reads faces. Give it a photo and it finds the face, crops it to 48 by 48 grey pixels, and names one of seven moods: angry, disgust, fear, happy, neutral, sad or surprise.

**The trained file isn't here.** Without `cnn_full_model.pth`, the code loads but can't predict anything.

| File | What it does |
|---|---|
| [`XCeptionV1.py`](XCeptionV1.py) | The network, an Xception design set up for small grey photos and trained on FER2013 |
| [`face_preprocessing.py`](face_preprocessing.py) | Finds and crops the face with MediaPipe |
| [`emotion_model.py`](emotion_model.py) | Loads the trained file, and turns faces into moods |
| [`webcam.py`](webcam.py) | Reads moods live from a webcam |
| [`webcam1.py`](webcam1.py) | Reads moods from a set number of frames, the way Happy.me does |

It needs `torch`, `torchvision`, `mediapipe`, `pillow`, `numpy` and `opencv-python`.
