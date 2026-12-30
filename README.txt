# LED-Net: Lightweight Object Detection

A Streamlit app that detects objects in images, videos and live webcam feeds, using an ONNX model on the CPU.

## Features

- Image, video and webcam (live or snapshot) detection
- Adjustable confidence and NMS IoU thresholds
- Shows class scores, bounding boxes and inference time
- Video summary per class
- Downloads for the annotated video and CSV results

## Detectable Classes

The 20 Pascal VOC classes: aeroplane, bicycle, bird, boat, bottle, bus, car, cat, chair, cow, dining table, dog, horse, motorbike, person, potted plant, sheep, sofa, train and TV monitor.

## Tech Stack

Python, Streamlit, ONNX Runtime, OpenCV, NumPy, streamlit-webrtc

## Getting Started

```bash
git clone https://github.com/laxmimittal/LedNet.git
cd LedNet
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. Keep `lednet_fp32.onnx` in the same folder as `app.py`. On macOS or Linux, activate with `source venv/bin/activate`.

## Author

[laxmimittal](https://github.com/laxmimittal)
