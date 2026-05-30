# Violence Detection

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow)
![Gradio](https://img.shields.io/badge/Gradio-4.0%2B-orange)

Violence Detection is an inference-only Python project that accepts a video file, loads a pretrained HuggingFace violence/crime detection model, scores clips or frames, smooths predictions with sliding-window voting, and exports timestamped detections, a confidence chart, a CSV file, and an annotated video.

## Project Structure

```text
violence-detection/
├── model_loader.py
├── video_utils.py
├── inference.py
├── app.py
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

The model downloads automatically on first run, roughly 300MB depending on the checkpoint. No dataset is needed because this project only performs inference.

## Run CLI

```bash
python inference.py --video path/to/video.mp4 --threshold 0.5
```

Outputs:

- `results.csv`
- `confidence_chart.png`
- `output_annotated.mp4`

Example console output:

```text
Violence detected at:
-> 00:12 - 00:18  (confidence: 91%)
-> 01:45 - 01:52  (confidence: 87%)
```

## Run Gradio App

```bash
python app.py
```

Open the local Gradio URL, upload an MP4, AVI, or MOV file, adjust the threshold, and click **Analyze**.

## Demo

Add a GIF here showing the upload, confidence chart, timestamp table, and annotated video output.

## Model Credits

The loader tries these HuggingFace models in order:

1. Primary: [Nikeytas/videomae-crime-detector-production-v1](https://huggingface.co/Nikeytas/videomae-crime-detector-production-v1), a VideoMAE model fine-tuned on UCF Crime for video classification.
2. Fallback: [jaranohaal/vit-base-violence-detection](https://huggingface.co/jaranohaal/vit-base-violence-detection), a ViT model fine-tuned on Real Life Violence Situations for frame classification.

## Notes

- No training code is included.
- CPU inference is supported, though GPU inference is faster when CUDA is available.
- If HuggingFace is unreachable during first run, connect to the internet and try again. Once downloaded, HuggingFace can reuse the local cache.
