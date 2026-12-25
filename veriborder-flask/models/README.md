# Face models (OpenCV DNN, ONNX)

| File | Model | Source | Licence |
|---|---|---|---|
| `face_detection_yunet_2023mar.onnx` | YuNet face detector | https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet | MIT |
| `face_recognition_sface_2021dec.onnx` | SFace 128-number face embedding | https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface | Apache 2.0 |

Both run on the CPU inside OpenCV (`cv2.FaceDetectorYN`, `cv2.FaceRecognizerSF`), so the app needs
no TensorFlow, PyTorch or dlib. If a file is missing, face verification reports itself as
unavailable and the rest of the screening still works.
