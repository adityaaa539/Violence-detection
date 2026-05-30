"""Command-line inference for the violence detection project."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from model_loader import LoadedModel, load_model, violent_class_index
from video_utils import (
    extract_clips,
    extract_frames_per_second,
    frames_to_timestamps,
    get_video_info,
    save_annotated_video,
    seconds_to_timestamp,
)


def smooth_scores(scores: list[float], window: int = 3) -> list[float]:
    """Average each confidence with nearby scores to reduce jitter."""

    if not scores:
        return []
    smoothed = []
    radius = window // 2
    for idx in range(len(scores)):
        left = max(0, idx - radius)
        right = min(len(scores), idx + radius + 1)
        smoothed.append(float(np.mean(scores[left:right])))
    return smoothed


def _score_logits(logits: torch.Tensor, positive_index: int) -> float:
    if logits.shape[-1] == 1:
        return float(torch.sigmoid(logits)[0, 0].detach().cpu())
    probabilities = torch.softmax(logits, dim=-1)
    return float(probabilities[0, positive_index].detach().cpu())


def run_video_model(video_path: str | Path, loaded: LoadedModel) -> list[dict]:
    """Run the VideoMAE clip classifier over sliding clips."""

    info = get_video_info(video_path)
    clips = extract_clips(video_path, clip_len=16, stride=8)
    positive_index = violent_class_index(loaded.model)
    predictions = []

    for start_frame, end_frame, frames in clips:
        # The processor handles model-specific tensor layout and normalization.
        inputs = loaded.processor(list(frames), return_tensors="pt")
        inputs = {name: value.to(loaded.device) for name, value in inputs.items()}
        with torch.no_grad():
            outputs = loaded.model(**inputs)
        confidence = _score_logits(outputs.logits, positive_index)
        predictions.append(
            {
                "start_frame": start_frame,
                "end_frame": end_frame,
                "start_seconds": start_frame / info.fps,
                "end_seconds": end_frame / info.fps,
                "confidence": confidence,
            }
        )

    smoothed = smooth_scores([item["confidence"] for item in predictions], window=3)
    for item, score in zip(predictions, smoothed):
        item["smoothed_confidence"] = score
    return predictions


def run_image_model(video_path: str | Path, loaded: LoadedModel) -> list[dict]:
    """Run the ViT fallback classifier on one frame per second."""

    info = get_video_info(video_path)
    frames = extract_frames_per_second(video_path)
    positive_index = violent_class_index(loaded.model)
    predictions = []

    for frame_index, frame in frames:
        image = Image.fromarray(frame)
        inputs = loaded.processor(images=image, return_tensors="pt")
        inputs = {name: value.to(loaded.device) for name, value in inputs.items()}
        with torch.no_grad():
            outputs = loaded.model(**inputs)
        confidence = _score_logits(outputs.logits, positive_index)
        start_seconds = frame_index / info.fps
        predictions.append(
            {
                "start_frame": frame_index,
                "end_frame": min(frame_index + int(info.fps), info.frame_count - 1),
                "start_seconds": start_seconds,
                "end_seconds": min(start_seconds + 1.0, info.duration),
                "confidence": confidence,
            }
        )

    smoothed = smooth_scores([item["confidence"] for item in predictions], window=3)
    for item, score in zip(predictions, smoothed):
        item["smoothed_confidence"] = score
    return predictions


def merge_violent_segments(predictions: list[dict], threshold: float) -> list[dict]:
    """Merge adjacent flagged windows into human-readable segments."""

    segments: list[dict] = []
    for item in predictions:
        score = item.get("smoothed_confidence", item["confidence"])
        if score <= threshold:
            continue

        if segments and item["start_seconds"] <= segments[-1]["end_seconds"] + 1.0:
            segments[-1]["end_seconds"] = max(segments[-1]["end_seconds"], item["end_seconds"])
            segments[-1]["confidence"] = max(segments[-1]["confidence"], score)
        else:
            segments.append(
                {
                    "start_seconds": item["start_seconds"],
                    "end_seconds": item["end_seconds"],
                    "confidence": score,
                }
            )

    for segment in segments:
        segment["start"] = seconds_to_timestamp(segment["start_seconds"])
        segment["end"] = seconds_to_timestamp(segment["end_seconds"])
        segment["confidence"] = round(float(segment["confidence"]), 4)
    return segments


def plot_confidence(predictions: list[dict], threshold: float, output_path: str | Path | None = None):
    """Create a matplotlib confidence-over-time chart."""

    fig, ax = plt.subplots(figsize=(10, 4.5))
    times = [item["start_seconds"] for item in predictions]
    scores = [item.get("smoothed_confidence", item["confidence"]) for item in predictions]
    raw_scores = [item["confidence"] for item in predictions]

    ax.plot(times, raw_scores, color="#8aa0b8", alpha=0.45, label="Raw confidence")
    ax.plot(times, scores, color="#c62828", linewidth=2.3, label="Smoothed confidence")
    ax.axhline(threshold, color="#222222", linestyle="--", linewidth=1, label=f"Threshold {threshold:.2f}")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Violence confidence")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()

    if output_path is not None:
        fig.savefig(output_path, dpi=160)
    return fig


def save_results_csv(segments: list[dict], output_path: str | Path = "results.csv") -> str:
    rows = [
        {
            "start": segment["start"],
            "end": segment["end"],
            "confidence": segment["confidence"],
            "confidence_percent": round(segment["confidence"] * 100, 2),
        }
        for segment in segments
    ]
    pd.DataFrame(rows, columns=["start", "end", "confidence", "confidence_percent"]).to_csv(
        output_path, index=False
    )
    return str(output_path)


def analyze_video(
    video_path: str | Path,
    threshold: float = 0.5,
    output_dir: str | Path = ".",
    loaded_model: LoadedModel | None = None,
) -> dict:
    """Shared inference entry point for CLI and Gradio."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    loaded = loaded_model or load_model()
    info = get_video_info(video_path)

    if loaded.kind == "video":
        predictions = run_video_model(video_path, loaded)
    else:
        predictions = run_image_model(video_path, loaded)

    segments = merge_violent_segments(predictions, threshold)
    csv_path = save_results_csv(segments, output_dir / "results.csv")
    chart_path = output_dir / "confidence_chart.png"
    fig = plot_confidence(predictions, threshold, chart_path)
    annotated_path = save_annotated_video(video_path, output_dir / "output_annotated.mp4", segments)

    public_segments = [
        {
            "start": segment["start"],
            "end": segment["end"],
            "confidence": segment["confidence"],
        }
        for segment in segments
    ]

    return {
        "model_id": loaded.model_id,
        "model_kind": loaded.kind,
        "duration": info.duration,
        "segments": public_segments,
        "segments_internal": segments,
        "predictions": predictions,
        "figure": fig,
        "chart_path": str(chart_path),
        "csv_path": csv_path,
        "annotated_video_path": annotated_path,
    }


def print_results(result: dict) -> None:
    print(f"Model used: {result['model_id']}")
    print(f"Video duration: {seconds_to_timestamp(result['duration'])}")

    segments = result["segments"]
    if not segments:
        print("No violence detected.")
        return

    print("Violence detected at:")
    for segment in segments:
        percent = int(round(segment["confidence"] * 100))
        print(f"-> {segment['start']} - {segment['end']}  (confidence: {percent}%)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run violence detection on a video file.")
    parser.add_argument("--video", required=True, help="Path to MP4, AVI, or MOV video.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Violence confidence threshold.")
    parser.add_argument("--output-dir", default=".", help="Directory for CSV, chart, and annotated video.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < args.threshold < 1.0:
        raise ValueError("--threshold must be between 0 and 1.")
    result = analyze_video(args.video, threshold=args.threshold, output_dir=args.output_dir)
    print_results(result)
    print(f"Saved CSV: {result['csv_path']}")
    print(f"Saved chart: {result['chart_path']}")
    print(f"Saved annotated video: {result['annotated_video_path']}")


if __name__ == "__main__":
    main()
