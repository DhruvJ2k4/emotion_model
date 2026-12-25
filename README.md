# Facial-expression classifier · model card

The vision component of [Happy.me](https://github.com/DhruvJ2k4/Happy.me-Chatbot). The architecture uses depthwise separable convolutions for small grayscale face crops.

| Property | Value |
|---|---|
| Input | One 48 × 48 grayscale face crop |
| Network | Xception-style classifier |
| Reference dataset | FER2013 |
| Output labels | Angry, disgust, fear, happy, neutral, sad, surprise |
| Inference artifact | Supply `cnn_full_model.pth` separately. This checkout contains the architecture and preprocessing code. |
| Intended use | Local student experiments with consent. A predicted expression cannot establish a person’s emotional state. |

## Inspect the network without trained weights

```python
import torch
from XCeptionV1 import Xception

model = Xception().eval()
with torch.no_grad():
    print(model(torch.zeros(1, 1, 48, 48)).shape)  # torch.Size([1, 7])
```

This checks the output shape only.

| File | What it does |
|---|---|
| [`XCeptionV1.py`](XCeptionV1.py) | The network, an Xception design set up for small grey photos and trained on FER2013 |
| [`face_preprocessing.py`](face_preprocessing.py) | Finds and crops the face with MediaPipe |
| [`emotion_model.py`](emotion_model.py) | Loads the trained file, and classifies expression labels |
| [`webcam.py`](webcam.py) | Classifies frames live from a webcam |
| [`webcam1.py`](webcam1.py) | Classifies frames from a set number of frames, the way Happy.me does |

It needs `torch`, `torchvision`, `mediapipe`, `pillow`, `numpy` and `opencv-python`.
