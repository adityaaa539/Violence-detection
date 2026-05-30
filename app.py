"""Gradio interface for violence detection inference."""

from __future__ import annotations

import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd

from inference import analyze_video
from model_loader import load_model
from video_utils import seconds_to_timestamp


MODEL = None


def get_model_once():
    global MODEL
    if MODEL is None:
        MODEL = load_model()
    return MODEL


def analyze(video_path: str, threshold: float):
    if not video_path:
        raise gr.Error("Please upload a video file first.")

    output_dir = Path(tempfile.mkdtemp(prefix="violence_detection_"))
    try:
        result = analyze_video(
            video_path,
            threshold=threshold,
            output_dir=output_dir,
            loaded_model=get_model_once(),
        )
    except Exception as exc:
        raise gr.Error(str(exc)) from exc

    rows = [
        {
            "Start": segment["start"],
            "End": segment["end"],
            "Confidence": f"{segment['confidence'] * 100:.1f}%",
        }
        for segment in result["segments"]
    ]
    table = pd.DataFrame(rows, columns=["Start", "End", "Confidence"])

    segment_count = len(result["segments"])
    duration = seconds_to_timestamp(result["duration"])
    if segment_count == 0:
        summary = f"No violence detected. Duration: {duration}. Violent segments found: 0."
    else:
        summary = (
            f"Duration: {duration}. Violent segments found: {segment_count}. "
            f"Model: {result['model_id']}."
        )

    return summary, result["figure"], table, result["csv_path"], result["annotated_video_path"]


with gr.Blocks(title="Violence Detection") as demo:
    gr.Markdown("# Violence Detection")
    gr.Markdown("Upload a video and run pretrained HuggingFace inference. No training or dataset is required.")

    with gr.Row():
        with gr.Column(scale=1):
            video_input = gr.Video(label="Video upload")
            threshold = gr.Slider(
                minimum=0.1,
                maximum=0.9,
                value=0.5,
                step=0.05,
                label="Detection threshold",
            )
            analyze_button = gr.Button("Analyze", variant="primary")
        with gr.Column(scale=2):
            summary = gr.Textbox(label="Summary", interactive=False)
            chart = gr.Plot(label="Confidence over time")
            table = gr.Dataframe(label="Detected timestamps", interactive=False)
            csv_file = gr.File(label="Download results.csv")
            annotated_video = gr.Video(label="Annotated video")

    analyze_button.click(
        fn=analyze,
        inputs=[video_input, threshold],
        outputs=[summary, chart, table, csv_file, annotated_video],
        show_progress="full",
    )


if __name__ == "__main__":
    demo.launch()
