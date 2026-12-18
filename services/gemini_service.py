"""Gemini AI service for resume matching and adaptive interviewing."""

import json
import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

GEMINI_MODEL = "gemini-3.5-flash-lite"
_client: Optional[genai.Client] = None


def get_gemini_client() -> genai.Client:
    """Return a singleton Google GenAI client initialized from GEMINI_API_KEY."""
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY", "")
        if not api_key:
            raise ValueError("GEMINI_API_KEY must be set in the .env file.")
        _client = genai.Client(api_key=api_key)
    return _client


def _generate_json(prompt: str, system_instruction: str) -> dict[str, Any]:
    """Call Gemini with structured JSON output enabled and parse the response."""
    client = get_gemini_client()
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            temperature=0.3,
        ),
    )
    return json.loads(response.text)


def match_resume(
    resume_text: str,
    job_description: str,
    required_skills: str,
) -> dict[str, Any]:
    """Evaluate how well a candidate's resume matches a job description.

    Returns:
        {
            "match_score": float (0-100),
            "extracted_skills": list[str],
            "reasoning": str,
        }
    """
    system_instruction = (
        "You are an expert technical recruiter. Analyze the candidate's resume "
        "against the job description and required skills. "
        "Respond ONLY with a JSON object matching this exact schema: "
        '{"match_score": float, "extracted_skills": list[str], "reasoning": str}. '
        "match_score must be a number between 0 and 100."
    )
    prompt = (
        f"Job Description:\n{job_description}\n\n"
        f"Required Skills:\n{required_skills}\n\n"
        f"Candidate Resume:\n{resume_text}"
    )

    logger.info("[Gemini match_resume] Calling %s for resume matching...", GEMINI_MODEL)
    result = _generate_json(prompt, system_instruction)
    parsed = {
        "match_score": float(result.get("match_score", 0.0)),
        "extracted_skills": list(result.get("extracted_skills", [])),
        "reasoning": str(result.get("reasoning", "")),
    }
    logger.info(
        "[Gemini match_resume] Score=%.2f | Extracted=%s",
        parsed["match_score"],
        parsed["extracted_skills"],
    )
    return parsed


def run_adaptive_interview_turn(
    job_description: str,
    resume_summary: str,
    chat_history: list[dict[str, Any]],
    last_answer: str,
) -> dict[str, Any]:
    """Evaluate the candidate's latest answer and generate the next adaptive question.

    Adaptive rule:
    - If answer_score < 60: generate a targeted probing follow-up on the weak concept.
    - If answer_score >= 60: advance to a deeper technical or behavioral question.
    - Conclude after 5-6 turns (set is_complete=True).

    Returns:
        {
            "answer_score": float (0-100),
            "contextual_score": float (0-100),
            "evaluation_note": str,
            "next_question": str,
            "is_complete": bool,
        }
    """
    turn_count = len(chat_history)
    question_count = turn_count + 1
    system_instruction = (
        "You are an AI-based virtual technical interviewer. "
        "Evaluate the candidate's latest answer in the context of the job description, "
        "their resume, and the conversation history. "
        "Follow these adaptive rules strictly:\n"
        "1. Score answer_score (0-100) for technical accuracy and completeness.\n"
        "2. Score contextual_score (0-100) for relevance to the role and communication clarity.\n"
        "3. If answer_score < 60, set question_strategy to 'probe' and generate a targeted "
        "probing follow-up question on the weak concept.\n"
        "4. If answer_score >= 60, set question_strategy to 'progress' and advance to a deeper "
        "technical edge case, system design trade-off, or behavioral question tied to their resume.\n"
        "5. Conclude the interview once question_count >= 6 (after 5-6 candidate turns) by setting "
        "is_complete to true and providing a polite closing message in next_question.\n"
        "Respond ONLY with a JSON object matching this exact schema: "
        '{"answer_score": float, "contextual_score": float, "evaluation_note": str, '
        '"question_strategy": str, "next_question": str, "is_complete": bool}.'
    )

    history_text = json.dumps(chat_history, indent=2) if chat_history else "[]"
    prompt = (
        f"Job Description:\n{job_description}\n\n"
        f"Candidate Resume Summary:\n{resume_summary}\n\n"
        f"Question Count (including this turn): {question_count}\n"
        f"Chat History:\n{history_text}\n\n"
        f"Candidate's Last Answer:\n{last_answer}"
    )

    result = _generate_json(prompt, system_instruction)
    answer_score = float(result.get("answer_score", 0.0))
    strategy = str(result.get("question_strategy", "")).strip().lower()
    if strategy not in ("probe", "progress", "deepen"):
        strategy = "probe" if answer_score < 60 else "progress"

    is_complete = bool(result.get("is_complete", False)) or (question_count >= 6)

    return {
        "answer_score": answer_score,
        "contextual_score": float(result.get("contextual_score", 0.0)),
        "evaluation_note": str(result.get("evaluation_note", "")),
        "question_strategy": strategy,
        "next_question": str(result.get("next_question", "")),
        "question_count": question_count,
        "is_complete": is_complete,
    }


def calculate_final_score(
    nlp_score: float,
    emotion_score: float,
    contextual_score: float,
) -> float:
    """Calculate the weighted fusion scorecard final score (0-100 scale).

    Formula: 0.75 * NLP_Score + 0.15 * Emotion_Score + 0.10 * Contextual_Score
    """
    raw = (0.75 * float(nlp_score)) + (0.15 * float(emotion_score)) + (0.10 * float(contextual_score))
    return round(max(0.0, min(100.0, raw)), 2)


def generate_feedback_summary(
    job_description: str,
    transcript: list[dict[str, Any]],
    nlp_score: float,
    emotion_score: float,
    contextual_score: float,
    final_score: float,
) -> dict[str, Any]:
    """Generate structured HR feedback summary with strengths, areas for improvement, and tagged evidence quotes."""
    system_instruction = (
        "You are an expert HR interviewer summarizing a completed technical interview. "
        "Respond ONLY with a JSON object matching this exact schema: "
        '{"overall_verdict": str, "strengths": list[str], "areas_for_improvement": list[str], '
        '"evidence_quotes": [{"quote": str, "tag": str}]}. '
        "Include 2-4 concise bullet points for strengths and areas_for_improvement, and 2-3 verbatim "
        "evidence quotes from the candidate's answers with a short descriptive tag."
    )
    prompt = (
        f"Job Description:\n{job_description}\n\n"
        f"Scores: NLP={nlp_score}, Emotion={emotion_score}, "
        f"Contextual={contextual_score}, Final={final_score}\n\n"
        f"Interview Transcript:\n{json.dumps(transcript, indent=2)}"
    )

    result = _generate_json(prompt, system_instruction)
    return {
        "overall_verdict": str(result.get("overall_verdict", result.get("overall_recommendation", ""))),
        "strengths": list(result.get("strengths", [])),
        "areas_for_improvement": list(result.get("areas_for_improvement", result.get("weaknesses", []))),
        "evidence_quotes": list(result.get("evidence_quotes", [])),
    }
