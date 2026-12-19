"""Gemini Live API service for persistent WebSocket voice-to-voice streaming."""

import asyncio
import base64
import io
import json
import logging
import os
import wave
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import types
from simple_websocket import ConnectionClosed

from services.emotion_service import smooth_emotion_scores
from services.gemini_service import calculate_final_score, generate_feedback_summary
from services.supabase_client import (
    get_application_by_id,
    get_job_by_id,
    update_application,
)

load_dotenv()

logger = logging.getLogger(__name__)
GEMINI_LIVE_VOICE_MODEL = "gemini-4-live"
_LIVE_INTERVIEW_SYSTEM_INSTRUCTION = (
    "Concise technical interviewer; replies under 35 words. After each answer, state one specific "
    "gap or unclear point (or one strength if complete), then ask one new, focused question. "
    "No invented gaps or multipart questions. On the final turn, thank the candidate and end "
    "without a question."
)


class _AsyncWebSocketAdapter:
    def __init__(self, websocket: Any):
        self._websocket = websocket

    def __aiter__(self) -> "_AsyncWebSocketAdapter":
        return self

    async def __anext__(self) -> str | bytes:
        message = await asyncio.to_thread(self._websocket.receive)
        if message is None:
            raise StopAsyncIteration
        return message

    async def send(self, message: str | bytes) -> None:
        await asyncio.to_thread(self._websocket.send, message)


async def _persist_application_update(
    websocket: Any,
    application_id: str,
    updates: dict[str, Any],
) -> bool:
    try:
        await asyncio.to_thread(update_application, application_id, updates)
    except httpx.TimeoutException:
        logger.exception("Timed out saving interview updates for application %s", application_id)
        await websocket.send(json.dumps({
            "type": "persistence_error",
            "message": "Saving the completed interview timed out. The transcript remains in this browser's local storage.",
        }))
        return False
    return True


def _get_live_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        raise ValueError("GEMINI_API_KEY must be set in the .env file.")
    return genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})


def _pcm24k_to_wav_b64(pcm_bytes: bytes, sample_rate: int = 24000) -> str:
    """Wrap raw 16-bit mono PCM bytes in a WAV header and return base64 string."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def _voice_to_voice_async(
    pcm_16k_bytes: Optional[bytes] = None,
    text_prompt: Optional[str] = None,
    system_instruction: str = _LIVE_INTERVIEW_SYSTEM_INSTRUCTION,
) -> dict[str, str]:
    """Run a single voice-to-voice turn using Gemini Live API (used by /live-voice-test)."""
    client = _get_live_client()
    config = {
        "response_modalities": ["AUDIO"],
        "input_audio_transcription": {},
        "output_audio_transcription": {},
        "realtime_input_config": {
            "automatic_activity_detection": {
                "disabled": False,
                "end_of_speech_sensitivity": "END_SENSITIVITY_LOW",
                "prefix_padding_ms": 100,
                "silence_duration_ms": 2000,
            }
        },
        "system_instruction": system_instruction,
    }

    audio_chunks: list[bytes] = []
    input_transcript_parts: list[str] = []
    output_transcript_parts: list[str] = []

    async with client.aio.live.connect(
        model=GEMINI_LIVE_VOICE_MODEL, config=config
    ) as session:
        if pcm_16k_bytes:
            await session.send_realtime_input(
                audio=types.Blob(data=pcm_16k_bytes, mime_type="audio/pcm;rate=16000")
            )
            await session.send_realtime_input(audio_stream_end=True)
        elif text_prompt:
            await session.send_realtime_input(text=text_prompt)

        async for response in session.receive():
            sc = getattr(response, "server_content", None)
            if not sc:
                continue
            in_tr = getattr(sc, "input_transcription", None)
            if in_tr and getattr(in_tr, "text", None):
                input_transcript_parts.append(in_tr.text)
            out_tr = getattr(sc, "output_transcription", None)
            if out_tr and getattr(out_tr, "text", None):
                output_transcript_parts.append(out_tr.text)
            if getattr(sc, "model_turn", None):
                for part in sc.model_turn.parts:
                    inline = getattr(part, "inline_data", None)
                    if inline and getattr(inline, "data", None):
                        audio_chunks.append(inline.data)
            if getattr(sc, "turn_complete", False):
                break

    wav_b64 = _pcm24k_to_wav_b64(b"".join(audio_chunks)) if audio_chunks else ""
    return {
        "transcript": "".join(input_transcript_parts).strip(),
        "ai_transcript": "".join(output_transcript_parts).strip(),
        "audio_wav_b64": wav_b64,
        "voice_model": GEMINI_LIVE_VOICE_MODEL,
    }


def run_live_voice_turn(
    pcm_16k_b64: Optional[str] = None,
    text_prompt: Optional[str] = None,
    system_instruction: str = _LIVE_INTERVIEW_SYSTEM_INSTRUCTION,
) -> dict[str, str]:
    """Synchronous wrapper for Flask routes."""
    pcm_bytes = base64.b64decode(pcm_16k_b64) if pcm_16k_b64 else None
    return asyncio.run(
        _voice_to_voice_async(
            pcm_16k_bytes=pcm_bytes,
            text_prompt=text_prompt,
            system_instruction=system_instruction,
        )
    )


# --- Persistent WebSocket Streaming Bridge ---

async def _handle_interview_ws(websocket: Any) -> None:
    """Bridge browser WebSocket directly to a persistent Gemini Live session."""
    raw_path = getattr(getattr(websocket, "request", None), "path", None) or getattr(websocket, "path", "/")
    query = parse_qs(urlparse(raw_path).query)
    application_id = (query.get("application_id") or [None])[0]

    system_instruction = _LIVE_INTERVIEW_SYSTEM_INSTRUCTION
    transcript: list[dict[str, Any]] = []
    job_description = ""

    if application_id:
        try:
            app_row = await asyncio.to_thread(get_application_by_id, application_id)
        except httpx.TimeoutException:
            logger.exception("Timed out loading application %s for live interview", application_id)
            await websocket.send(json.dumps({
                "type": "server_error",
                "message": "The interview could not load your application because the database request timed out. Please reconnect.",
            }))
            return
        if app_row:
            transcript = app_row.get("transcript") or []
            try:
                job = await asyncio.to_thread(get_job_by_id, app_row["job_id"])
            except httpx.TimeoutException:
                logger.exception("Timed out loading the job for application %s", application_id)
                await websocket.send(json.dumps({
                    "type": "server_error",
                    "message": "The interview could not load the job details because the database request timed out. Please reconnect.",
                }))
                return
            job_description = job["description"] if job else ""
            system_instruction = (
                f"{_LIVE_INTERVIEW_SYSTEM_INSTRUCTION} "
                f"Role: {job['title'] if job else 'Software Engineer'}. "
                f"JD: {job_description[:1200]}. "
                f"Resume: {(app_row.get('resume_text') or '')[:800]}."
            )

    client = _get_live_client()
    config = {
        "response_modalities": ["AUDIO"],
        "input_audio_transcription": {},
        "output_audio_transcription": {},
        "realtime_input_config": {
            "automatic_activity_detection": {
                "disabled": False,
                "end_of_speech_sensitivity": "END_SENSITIVITY_LOW",
                "prefix_padding_ms": 100,
                "silence_duration_ms": 2000,
            }
        },
        "system_instruction": system_instruction,
    }

    async with client.aio.live.connect(
        model=GEMINI_LIVE_VOICE_MODEL, config=config
    ) as gemini_session:

        async def browser_to_gemini() -> None:
            try:
                async for message in websocket:
                    if isinstance(message, bytes):
                        await gemini_session.send_realtime_input(
                            audio=types.Blob(data=message, mime_type="audio/pcm;rate=16000")
                        )
                    else:
                        data = json.loads(message)
                        msg_type = data.get("type")
                        if msg_type == "audio_end":
                            await gemini_session.send_realtime_input(audio_stream_end=True)
                        elif msg_type == "text" and data.get("text"):
                            await gemini_session.send_realtime_input(text=data["text"])
            except ConnectionClosed:
                pass

        async def gemini_to_browser() -> None:
            in_parts: list[str] = []
            out_parts: list[str] = []

            try:
                while True:
                    async for response in gemini_session.receive():
                        va = getattr(response, "voice_activity", None)
                        if va and getattr(va, "voice_activity_type", None):
                            await websocket.send(json.dumps({
                                "type": "vad_activity",
                                "activity": str(va.voice_activity_type),
                            }))

                        sc = getattr(response, "server_content", None)
                        if not sc:
                            continue

                        if getattr(sc, "interrupted", False):
                            out_parts.clear()
                            await websocket.send(json.dumps({"type": "interrupted"}))

                        in_tr = getattr(sc, "input_transcription", None)
                        if in_tr and getattr(in_tr, "text", None):
                            in_parts.append(in_tr.text)
                            await websocket.send(json.dumps({
                                "type": "input_transcript",
                                "text": in_tr.text,
                            }))

                        out_tr = getattr(sc, "output_transcription", None)
                        if out_tr and getattr(out_tr, "text", None):
                            out_parts.append(out_tr.text)
                            await websocket.send(json.dumps({
                                "type": "output_transcript",
                                "text": out_tr.text,
                            }))

                        if getattr(sc, "model_turn", None):
                            for part in sc.model_turn.parts:
                                inline = getattr(part, "inline_data", None)
                                if inline and getattr(inline, "data", None):
                                    # Stream raw 24kHz PCM bytes directly to browser
                                    await websocket.send(inline.data)

                        if getattr(sc, "turn_complete", False):
                            user_text = "".join(in_parts).strip()
                            ai_text = "".join(out_parts).strip()
                            in_parts.clear()
                            out_parts.clear()

                            turn_count = len(transcript) + 1
                            is_complete = turn_count >= 6
                            transcript_entry = None
                            if user_text or ai_text:
                                transcript_entry = {
                                    "question_count": turn_count,
                                    "question_strategy": "live_ws",
                                    "answer": user_text or "(Spoken response)",
                                    "next_question": ai_text,
                                }
                                transcript.append(transcript_entry)
                            if application_id and transcript_entry:
                                updates: dict[str, Any] = {"transcript": transcript}
                                if is_complete:
                                    updates["status"] = "completed"
                                    try:
                                        latest_app = await asyncio.to_thread(
                                            get_application_by_id, application_id
                                        ) or {}
                                        emotion_score = smooth_emotion_scores(
                                            latest_app.get("emotion_logs") or []
                                        )
                                        nlp_score = 75.0
                                        contextual_score = 75.0
                                        final_score = calculate_final_score(
                                            nlp_score, emotion_score, contextual_score
                                        )
                                        updates.update({
                                            "nlp_score": nlp_score,
                                            "emotion_score": emotion_score,
                                            "contextual_score": contextual_score,
                                            "final_score": final_score,
                                        })
                                    except httpx.TimeoutException:
                                        logger.exception(
                                            "Timed out loading score inputs for application %s",
                                            application_id,
                                        )
                                        await websocket.send(json.dumps({
                                            "type": "persistence_error",
                                            "message": "Loading the final score timed out. The interview transcript will still be saved.",
                                        }))
                                    else:
                                        try:
                                            feedback_summary = await asyncio.to_thread(
                                                generate_feedback_summary,
                                                job_description=job_description,
                                                transcript=transcript,
                                                nlp_score=nlp_score,
                                                emotion_score=emotion_score,
                                                contextual_score=contextual_score,
                                                final_score=final_score,
                                            )
                                            updates["feedback_summary"] = feedback_summary
                                        except httpx.TimeoutException:
                                            logger.exception(
                                                "Timed out generating feedback for application %s",
                                                application_id,
                                            )
                                            await websocket.send(json.dumps({
                                                "type": "persistence_error",
                                                "message": "The feedback summary timed out. Your transcript and scores will still be saved.",
                                            }))
                                    await _persist_application_update(
                                        websocket, application_id, updates
                                    )

                            # Tell Gemini that the next candidate answer is the final one.
                            if turn_count == 5:
                                await gemini_session.send_client_content(
                                    turns=types.Content(
                                        role="user",
                                        parts=[types.Part(
                                            text="[Final answer: thank the candidate briefly and end without a question.]"
                                        )],
                                    ),
                                    turn_complete=False,
                                )

                            await websocket.send(json.dumps({
                                "type": "turn_complete",
                                "is_complete": is_complete,
                                "transcript_entry": transcript_entry,
                            }))
            except ConnectionClosed:
                pass

        await asyncio.gather(browser_to_gemini(), gemini_to_browser())


def run_live_voice_websocket(websocket: Any) -> None:
    """Run one browser WebSocket session on Flask's serving thread."""
    asyncio.run(_handle_interview_ws(_AsyncWebSocketAdapter(websocket)))
