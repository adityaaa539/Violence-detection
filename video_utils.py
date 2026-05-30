"""OpenCV helpers for extracting clips, frames, timestamps, and annotations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class VideoInfo:
    fps: float
    frame_count: int
    duration: float
    width: int
    height: int


def open_video(video_path: str | Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    return capture


def get_video_info(video_path: str | Path) -> VideoInfo:
    capture = open_video(video_path)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        capture.release()

    if fps <= 0 or frame_count <= 0:
        raise ValueError("The video appears to be corrupted or has no readable frames.")

    return VideoInfo(
        fps=float(fps),
        frame_count=frame_count,
        duration=frame_count / float(fps),
        width=width,
        height=height,
    )


def resize_frame(frame: np.ndarray, size: tuple[int, int] = (224, 224)) -> np.ndarray:
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def normalize_frame(frame_rgb: np.ndarray) -> np.ndarray:
    """Apply ImageNet normalization to an RGB uint8 frame."""

    frame = frame_rgb.astype(np.float32) / 255.0
    return (frame - IMAGENET_MEAN) / IMAGENET_STD


def _read_rgb_frame(capture: cv2.VideoCapture, frame_index: int) -> np.ndarray | None:
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame_bgr = capture.read()
    if not ok or frame_bgr is None:
        return None
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return resize_frame(frame_rgb)


def extract_clips(
    video_path: str | Path,
    clip_len: int = 16,
    stride: int = 8,
) -> list[tuple[int, int, np.ndarray]]:
    """Return clips as (start_frame, end_frame, frames_array).

    Each clip contains 16 evenly spaced resized RGB frames. For normal videos
    clips are sampled over a sliding frame window. If the video is shorter than
    clip_len, the last readable frame is repeated so inference can still run.
    """

    info = get_video_info(video_path)
    capture = open_video(video_path)
    clips: list[tuple[int, int, np.ndarray]] = []

    try:
        if info.frame_count <= clip_len:
            indices = np.linspace(0, max(info.frame_count - 1, 0), clip_len, dtype=int)
            frames = [_read_rgb_frame(capture, int(idx)) for idx in indices]
            valid_frames = [frame for frame in frames if frame is not None]
            if not valid_frames:
                raise ValueError("The video appears to contain no readable frames.")
            while len(valid_frames) < clip_len:
                valid_frames.append(valid_frames[-1].copy())
            return [(0, max(info.frame_count - 1, 0), np.stack(valid_frames[:clip_len]))]

        for start in range(0, info.frame_count, stride):
            end = min(start + clip_len - 1, info.frame_count - 1)
            indices = np.linspace(start, end, clip_len, dtype=int)
            frames = [_read_rgb_frame(capture, int(idx)) for idx in indices]
            valid_frames = [frame for frame in frames if frame is not None]
            if len(valid_frames) < clip_len:
                if not valid_frames:
                    continue
                while len(valid_frames) < clip_len:
                    valid_frames.append(valid_frames[-1].copy())
            clips.append((start, end, np.stack(valid_frames[:clip_len])))
            if end >= info.frame_count - 1:
                break
    finally:
        capture.release()

    if not clips:
        raise ValueError("No readable clips could be extracted from the video.")
    return clips


def extract_frames_per_second(video_path: str | Path) -> list[tuple[int, np.ndarray]]:
    """Extract one resized RGB frame per second for the ViT fallback model."""

    info = get_video_info(video_path)
    capture = open_video(video_path)
    frames: list[tuple[int, np.ndarray]] = []

    try:
        step = max(int(round(info.fps)), 1)
        for frame_index in range(0, info.frame_count, step):
            frame = _read_rgb_frame(capture, frame_index)
            if frame is not None:
                frames.append((frame_index, frame))
    finally:
        capture.release()

    if not frames:
        raise ValueError("No readable frames could be extracted from the video.")
    return frames


def frames_to_timestamps(frame_idx: int, fps: float) -> str:
    """Convert a frame index to MM:SS or HH:MM:SS."""

    total_seconds = int(round(frame_idx / max(fps, 1e-6)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def seconds_to_timestamp(seconds_float: float) -> str:
    total_seconds = int(round(seconds_float))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def frame_in_segments(frame_index: int, fps: float, segments: Iterable[dict]) -> bool:
    seconds = frame_index / max(fps, 1e-6)
    return any(segment["start_seconds"] <= seconds <= segment["end_seconds"] for segment in segments)


def save_annotated_video(
    video_path: str | Path,
    output_path: str | Path,
    segments: list[dict],
) -> str:
    """Write a copy of the video with a warning label on violent frames."""

    info = get_video_info(video_path)
    capture = open_video(video_path)
    output_path = str(output_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, info.fps, (info.width, info.height))

    if not writer.isOpened():
        capture.release()
        raise ValueError(f"Could not create annotated video: {output_path}")

    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            if frame_in_segments(frame_index, info.fps, segments):
                cv2.rectangle(frame, (0, 0), (info.width, 58), (0, 0, 180), -1)
                cv2.putText(
                    frame,
                    "WARNING: VIOLENCE DETECTED",
                    (18, 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            writer.write(frame)
            frame_index += 1
    finally:
        capture.release()
        writer.release()

    return output_path
