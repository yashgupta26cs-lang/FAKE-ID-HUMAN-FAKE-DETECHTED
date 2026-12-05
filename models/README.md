# Face models (OpenCV DNN, ONNX)

| File | Model | Source | Licence |
|---|---|---|---|
| `face_detection_yunet_2023mar.onnx` | YuNet face detector | https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet | MIT |
| `face_recognition_sface_2021dec.onnx` | SFace 128-D face embedding | https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface | Apache 2.0 |

Both run through `cv2.FaceDetectorYN` / `cv2.FaceRecognizerSF` (OpenCV's own DNN module), so no
TensorFlow or PyTorch is needed. If the files are missing, `verifier.py` falls back to the
Haar cascade + LBP descriptor.
