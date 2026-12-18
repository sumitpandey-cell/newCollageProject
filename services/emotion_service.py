"""DeepFace webcam frame emotion analysis and score smoothing."""

import base64
from typing import Any

import cv2
import numpy as np
from deepface import DeepFace

FALLBACK_EMOTION_SCORE = 70.0

POSITIVE_EMOTIONS = ("happy", "neutral", "surprise")
NEGATIVE_EMOTIONS = ("fear", "sad", "angry", "disgust")


def decode_base64_image(image_b64: str) -> np.ndarray:
    """Decode a base64-encoded image string (with or without data URI prefix) to an OpenCV BGR array."""
    if "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1]
    img_bytes = base64.b64decode(image_b64)
    np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode base64 image.")
    return img


def compute_engagement_score(emotions: dict[str, float]) -> float:
    """Map raw DeepFace emotion probabilities (0-100) into a normalized 0-100 engagement/confidence score."""
    positive_sum = sum(float(emotions.get(e, 0.0)) for e in POSITIVE_EMOTIONS)
    negative_sum = sum(float(emotions.get(e, 0.0)) for e in NEGATIVE_EMOTIONS)
    total = positive_sum + negative_sum
    if total <= 0:
        return FALLBACK_EMOTION_SCORE

    # Positive emotions contribute toward 100; negative/stress emotions pull toward 0.
    raw_score = (positive_sum / total) * 100.0
    return round(max(0.0, min(100.0, raw_score)), 2)


def analyze_emotion_frame(image_b64: str) -> dict[str, Any]:
    """Analyze a single base64 JPEG frame with DeepFace facial & emotion detection.

    Detects no-face and multiple-face conditions and returns a warning message
    while falling back gracefully to 70.0 so the live interview never breaks.
    """
    try:
        img = decode_base64_image(image_b64)
        result = DeepFace.analyze(img, actions=["emotion"], enforce_detection=True)

        faces = result if isinstance(result, list) else [result]
        face_count = len(faces)
        if face_count == 0:
            return {
                "emotion_score": FALLBACK_EMOTION_SCORE,
                "dominant_emotion": "neutral",
                "emotions": {},
                "face_count": 0,
                "warning": "No face detected. Please stay clearly visible in front of the camera.",
                "fallback": True,
            }

        warning = None
        if face_count > 1:
            warning = f"Multiple faces detected ({face_count}). Please ensure only you are in the frame."

        face_data = faces[0]
        emotions = face_data.get("emotion", {})
        dominant_emotion = str(face_data.get("dominant_emotion", "neutral"))
        score = compute_engagement_score(emotions)

        return {
            "emotion_score": score,
            "dominant_emotion": dominant_emotion,
            "emotions": {k: round(float(v), 2) for k, v in emotions.items()},
            "face_count": face_count,
            "warning": warning,
            "fallback": False,
        }
    except Exception as exc:
        err_msg = str(exc).lower()
        warning = (
            "No face detected. Please stay clearly visible in front of the camera."
            if "face could not be detected" in err_msg or "no face" in err_msg
            else "Face detection unclear. Please check lighting and camera position."
        )
        return {
            "emotion_score": FALLBACK_EMOTION_SCORE,
            "dominant_emotion": "neutral",
            "emotions": {},
            "face_count": 0,
            "warning": warning,
            "fallback": True,
        }


def smooth_emotion_scores(emotion_logs: list[dict[str, Any]]) -> float:
    """Compute the average smoothed emotion score across all logged frames."""
    if not emotion_logs:
        return FALLBACK_EMOTION_SCORE
    scores = [
        float(entry.get("frame_score", entry.get("emotion_score", FALLBACK_EMOTION_SCORE)))
        for entry in emotion_logs
    ]
    return round(sum(scores) / len(scores), 2)


def rolling_smooth_score(
    emotion_logs: list[dict[str, Any]],
    current_score: float,
    window: int = 3,
) -> float:
    """Apply light temporal smoothing using a rolling average over the last `window` frames."""
    recent = [
        float(entry.get("frame_score", entry.get("emotion_score", FALLBACK_EMOTION_SCORE)))
        for entry in emotion_logs[-(window - 1) :]
    ] if window > 1 else []
    recent.append(float(current_score))
    return round(sum(recent) / len(recent), 2)
