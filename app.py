"""Main Flask application for the AI-Based Virtual Interviewer System."""

import io
import os
from datetime import datetime, timezone
from functools import wraps
from typing import Any

from dotenv import load_dotenv
from docx import Document
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from pypdf import PdfReader
from werkzeug.security import check_password_hash, generate_password_hash

from services.emotion_service import (
    analyze_emotion_frame,
    rolling_smooth_score,
    smooth_emotion_scores,
)
from services.gemini_service import (
    calculate_final_score,
    generate_feedback_summary,
    match_resume,
    run_adaptive_interview_turn,
)
from services.live_voice_service import run_live_voice_turn, start_ws_server
from services.supabase_client import (
    create_application,
    create_job,
    create_user,
    delete_application,
    get_application_by_id,
    get_applications_by_candidate,
    get_applications_by_job,
    get_active_jobs,
    get_candidate_resume,
    get_job_by_id,
    get_jobs_by_hr,
    get_user_by_email,
    get_user_by_id,
    save_candidate_resume,
    set_job_active,
    update_application,
    update_user_matched_jobs,
    upload_resume,
)

load_dotenv()

app = Flask(__name__, static_folder="public", static_url_path="")
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-key-change-me")
FLASK_HOST = os.getenv("FLASK_HOST", "127.0.0.1")
FLASK_PORT = int(os.getenv("FLASK_PORT", "5000"))
LIVE_VOICE_WS_HOST = os.getenv("LIVE_VOICE_WS_HOST", "127.0.0.1")
LIVE_VOICE_WS_PORT = int(os.getenv("LIVE_VOICE_WS_PORT", "5001"))


@app.route("/health", methods=["GET", "HEAD"])
def health():
    return "", 200


@app.before_request
def ensure_ws_server():
    """Ensure the Gemini Live WebSocket bridge is running regardless of how Flask was launched."""
    if request.endpoint != "health":
        start_ws_server(host=LIVE_VOICE_WS_HOST, port=LIVE_VOICE_WS_PORT)


def login_required(role: str | None = None):
    """Decorator to enforce session authentication and optional role check."""
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if "user_id" not in session:
                return redirect(url_for("login"))
            if role and session.get("role") != role:
                flash("Unauthorized access.", "error")
                return redirect(url_for("index"))
            return fn(*args, **kwargs)
        return wrapper
    return decorator


def extract_resume_text(filename: str, file_bytes: bytes) -> str:
    """Extract plain text from uploaded PDF, DOCX, or TXT resume bytes."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    if lower.endswith(".docx"):
        doc = Document(io.BytesIO(file_bytes))
        return "\n".join(p.text for p in doc.paragraphs).strip()
    return file_bytes.decode("utf-8", errors="ignore").strip()


# --- Auth Routes ---

@app.route("/")
def index():
    if "user_id" not in session:
        return redirect(url_for("login"))
    if session.get("role") == "hr":
        return redirect(url_for("hr_dashboard"))
    return redirect(url_for("candidate_dashboard"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html")

    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")
    user = get_user_by_email(email)

    if not user or not check_password_hash(user["password_hash"], password):
        flash("Invalid email or password.", "error")
        return redirect(url_for("login"))

    session["user_id"] = user["id"]
    session["user_name"] = user["name"]
    session["role"] = user["role"]
    return redirect(url_for("index"))


@app.route("/register", methods=["POST"])
def register():
    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")
    role = request.form.get("role", "candidate")

    if role not in ("hr", "candidate"):
        flash("Invalid role selected.", "error")
        return redirect(url_for("login"))

    if get_user_by_email(email):
        flash("An account with this email already exists.", "error")
        return redirect(url_for("login"))

    user = create_user(
        name=name,
        email=email,
        password_hash=generate_password_hash(password),
        role=role,
    )

    if role == "candidate":
        resume_file = request.files.get("resume")
        if resume_file and resume_file.filename:
            file_bytes = resume_file.read()
            raw_text = extract_resume_text(resume_file.filename, file_bytes)
            resume_url = None
            try:
                storage_path = f"{user['id']}/{resume_file.filename}"
                resume_url = upload_resume(
                    file_bytes=file_bytes,
                    file_path=storage_path,
                    content_type=resume_file.content_type or "application/pdf",
                )
            except Exception:
                pass

            if raw_text:
                parsed_data = {
                    "word_count": len(raw_text.split()),
                    "char_count": len(raw_text),
                    "preview": raw_text[:500],
                }
                save_candidate_resume(
                    candidate_id=user["id"],
                    file_name=resume_file.filename,
                    raw_text=raw_text,
                    resume_url=resume_url,
                    parsed_data=parsed_data,
                )

    session["user_id"] = user["id"]
    session["user_name"] = user["name"]
    session["role"] = user["role"]
    flash("Account created successfully!", "success")
    return redirect(url_for("index"))


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# --- HR Routes ---

@app.route("/hr/dashboard")
@login_required(role="hr")
def hr_dashboard():
    all_jobs = get_jobs_by_hr(session["user_id"])
    total_applications = 0
    shortlisted_count = 0
    for job in all_jobs:
        apps = get_applications_by_job(job["id"])
        job["applications_count"] = len(apps)
        total_applications += len(apps)
        shortlisted_count += sum(app.get("status") == "shortlisted" for app in apps)

    return render_template(
        "hr_dashboard.html",
        jobs=all_jobs,
        total_applications=total_applications,
        shortlisted_count=shortlisted_count,
    )


@app.route("/hr/jobs/<job_id>/applications")
@login_required(role="hr")
def hr_job_applications(job_id: str):
    job = get_job_by_id(job_id)
    if not job or job["hr_id"] != session["user_id"]:
        flash("Job not found.", "error")
        return redirect(url_for("hr_dashboard"))

    applications = get_applications_by_job(job_id)
    return render_template(
        "hr_applications.html",
        job=job,
        applications=applications,
    )


@app.route("/hr/jobs", methods=["POST"])
@login_required(role="hr")
def hr_create_job():
    title = request.form.get("title", "").strip()
    description = request.form.get("description", "").strip()
    skills = request.form.get("skills", "").strip()
    min_match_score = int(request.form.get("min_match_score", 70))
    auto_invite = request.form.get("auto_invite") == "on"

    create_job(
        hr_id=session["user_id"],
        title=title,
        description=description,
        skills=skills,
        min_match_score=min_match_score,
        auto_invite=auto_invite,
    )
    flash("Job posting created.", "success")
    return redirect(url_for("hr_dashboard"))


@app.route("/hr/jobs/<job_id>/active", methods=["POST"])
@login_required(role="hr")
def hr_set_job_active(job_id: str):
    job = get_job_by_id(job_id)
    if not job or job["hr_id"] != session["user_id"]:
        flash("Job not found.", "error")
        return redirect(url_for("hr_dashboard"))

    active_value = request.form.get("is_active", "")
    if active_value not in ("true", "false"):
        flash("Invalid job status.", "error")
        return redirect(url_for("hr_dashboard"))

    set_job_active(job_id, session["user_id"], active_value == "true")
    flash(f"Job is now {'active' if active_value == 'true' else 'inactive'}.", "success")
    return redirect(url_for("hr_dashboard"))


@app.route("/hr/application/<application_id>/status", methods=["POST"])
@login_required(role="hr")
def hr_update_status(application_id: str):
    status = request.form.get("status", "")
    allowed_statuses = {
        "pending_hr",
        "eligible",
        "in_progress",
        "completed",
        "shortlisted",
        "rejected",
    }
    application = get_application_by_id(application_id)
    job = get_job_by_id(application["job_id"]) if application else None
    if not job or job["hr_id"] != session["user_id"]:
        flash("Application not found.", "error")
        return redirect(url_for("hr_dashboard"))
    if status not in allowed_statuses:
        flash("Invalid application status.", "error")
        return redirect(url_for("hr_dashboard"))

    update_application(application_id, {"status": status})
    flash(f"Application status updated to {status}.", "success")
    return redirect(url_for("hr_job_applications", job_id=job["id"]))


@app.route("/hr/application/<application_id>/delete", methods=["POST"])
@login_required(role="hr")
def hr_delete_application(application_id: str):
    application = get_application_by_id(application_id)
    job = get_job_by_id(application["job_id"]) if application else None
    if not job or job["hr_id"] != session["user_id"]:
        flash("Application not found.", "error")
        return redirect(url_for("hr_dashboard"))

    delete_application(application_id)
    flash("Application deleted.", "success")
    return redirect(url_for("hr_job_applications", job_id=job["id"]))


# --- Candidate Routes ---

@app.route("/candidate/dashboard")
@login_required(role="candidate")
def candidate_dashboard():
    active_tab = request.args.get("tab", "matched")
    jobs = get_active_jobs()
    active_job_ids = {job["id"] for job in jobs}
    applications = get_applications_by_candidate(session["user_id"])
    applications_by_job_id = {
        application.get("job_id"): application for application in applications
    }
    matched_jobs = []
    resume = get_candidate_resume(session["user_id"])
    has_resume = bool(resume and resume.get("raw_text"))

    if active_tab == "matched":
        refresh = request.args.get("refresh") == "1"
        if has_resume and resume:
            user = get_user_by_id(session["user_id"])
            cached_matches = [
                job for job in ((user or {}).get("matched_jobs") or [])
                if job.get("id") in active_job_ids
            ]

            if cached_matches and not refresh:
                print(f"[MATCH CACHE] Returning {len(cached_matches)} cached matched jobs for user {session['user_id']}")
                matched_jobs = cached_matches
            else:
                print(f"[MATCH] Running Gemini matching (refresh={refresh}) for user {session['user_id']}")
                for job in jobs:
                    try:
                        result = match_resume(
                            resume_text=resume["raw_text"],
                            job_description=job["description"],
                            required_skills=job["skills"],
                        )
                        score = result["match_score"]
                        threshold = job.get("min_match_score", 70)
                        if score >= threshold:
                            job_copy = dict(job)
                            job_copy["match_score"] = score
                            job_copy["reasoning"] = result["reasoning"]
                            job_copy["extracted_skills"] = result["extracted_skills"]
                            matched_jobs.append(job_copy)
                    except Exception as exc:
                        print(f"[MATCH ERROR] Job '{job['title']}' failed: {exc}")
                        continue
                matched_jobs.sort(key=lambda j: j["match_score"], reverse=True)
                update_user_matched_jobs(session["user_id"], matched_jobs)

    return render_template(
        "candidate_dash.html",
        jobs=jobs,
        matched_jobs=matched_jobs,
        applications=applications,
        applications_by_job_id=applications_by_job_id,
        active_tab=active_tab,
        has_resume=has_resume,
    )


@app.route("/candidate/applications")
@login_required(role="candidate")
def candidate_applications():
    applications = get_applications_by_candidate(session["user_id"])
    return render_template("candidate_applications.html", applications=applications)


@app.route("/candidate/apply/<job_id>", methods=["POST"])
@login_required(role="candidate")
def candidate_apply(job_id: str):
    job = get_job_by_id(job_id)
    if not job or not job.get("is_active", True):
        flash("Job not found.", "error")
        return redirect(url_for("candidate_dashboard"))

    existing_applications = get_applications_by_candidate(session["user_id"])
    if any(application.get("job_id") == job_id for application in existing_applications):
        flash("You have already applied for this role. Only one interview attempt is allowed per job.", "error")
        return redirect(url_for("candidate_dashboard"))

    file = request.files.get("resume")
    resume_url = None
    resume_text = ""

    if file and file.filename:
        file_bytes = file.read()
        resume_text = extract_resume_text(file.filename, file_bytes)
        try:
            storage_path = f"{session['user_id']}/{job_id}_{file.filename}"
            resume_url = upload_resume(
                file_bytes=file_bytes,
                file_path=storage_path,
                content_type=file.content_type or "application/pdf",
            )
        except Exception:
            pass
    else:
        saved_resume = get_candidate_resume(session["user_id"])
        if saved_resume:
            resume_text = saved_resume.get("raw_text", "")
            resume_url = saved_resume.get("resume_url")

    if not resume_text:
        flash("Please upload a resume file.", "error")
        return redirect(url_for("candidate_dashboard"))

    match_result = match_resume(
        resume_text=resume_text,
        job_description=job["description"],
        required_skills=job["skills"],
    )
    match_score = match_result["match_score"]
    print(f"[APPLY MATCH] Job '{job['title']}' -> score={match_score}%")
    is_eligible = job.get("auto_invite", True) and match_score >= job.get("min_match_score", 70)
    status = "eligible" if is_eligible else "pending_hr"

    new_app = create_application(
        candidate_id=session["user_id"],
        job_id=job_id,
        resume_url=resume_url,
        resume_text=resume_text,
        match_score=match_score,
        status=status,
    )
    flash(f"Application submitted! Match score: {match_score:.1f}%", "success")
    if status == "eligible":
        return redirect(url_for("start_interview_page", application_id=new_app["id"]))
    return redirect(url_for("candidate_dashboard"))


# --- Interview & Emotion API Routes ---

@app.route("/start-interview/<application_id>")
@login_required(role="candidate")
def start_interview_page(application_id: str):
    application = get_application_by_id(application_id)
    if not application or application["candidate_id"] != session["user_id"]:
        flash("Interview not found.", "error")
        return redirect(url_for("candidate_dashboard"))
    if application["status"] != "eligible":
        flash("This interview has already been started or is not available. Only one interview attempt is allowed per job.", "error")
        return redirect(url_for("candidate_dashboard"))

    job = get_job_by_id(application["job_id"])
    return render_template(
        "start_interview.html",
        application_id=application_id,
        job_title=job["title"] if job else "Technical",
    )


@app.route("/interview/<application_id>")
@login_required(role="candidate")
def interview_page(application_id: str):
    application = get_application_by_id(application_id)
    if not application or application["candidate_id"] != session["user_id"]:
        flash("Interview not found.", "error")
        return redirect(url_for("candidate_dashboard"))
    launch_id = session.pop("interview_launch_id", None)
    if application["status"] != "in_progress" or launch_id != application_id:
        flash("This interview has already been started or completed. Only one interview attempt is allowed per job.", "error")
        return redirect(url_for("candidate_dashboard"))
    job = get_job_by_id(application["job_id"])
    return render_template(
        "interview.html",
        application_id=application_id,
        job_title=job["title"] if job else "Technical",
    )


@app.route("/api/interview/<application_id>/start", methods=["POST"])
@login_required(role="candidate")
def api_start_interview(application_id: str):
    application = get_application_by_id(application_id)
    if not application or application["candidate_id"] != session["user_id"]:
        return jsonify({"error": "Interview not found."}), 404
    if application["status"] != "eligible":
        return jsonify({"error": "Only one interview attempt is allowed for this job."}), 409
    update_application(application_id, {"status": "in_progress"})
    session["interview_launch_id"] = application_id
    return jsonify({"ok": True})


@app.route("/api/interview/<application_id>/turn", methods=["POST"])
@login_required(role="candidate")
def api_interview_turn(application_id: str):
    application = get_application_by_id(application_id)
    if not application or application["candidate_id"] != session["user_id"]:
        return jsonify({"error": "Unauthorized"}), 403

    job = get_job_by_id(application["job_id"])
    data = request.get_json(silent=True) or {}
    last_answer = str(data.get("answer", "")).strip()
    if not last_answer:
        return jsonify({"error": "Answer cannot be empty"}), 400

    transcript: list[dict[str, Any]] = application.get("transcript") or []

    turn_result = run_adaptive_interview_turn(
        job_description=job["description"] if job else "",
        resume_summary=(application.get("resume_text") or "")[:2000],
        chat_history=transcript,
        last_answer=last_answer,
    )

    transcript.append({
        "question_count": turn_result["question_count"],
        "question_strategy": turn_result["question_strategy"],
        "answer": last_answer,
        "answer_score": turn_result["answer_score"],
        "contextual_score": turn_result["contextual_score"],
        "evaluation_note": turn_result["evaluation_note"],
        "next_question": turn_result["next_question"],
    })

    updates: dict[str, Any] = {"transcript": transcript}

    if turn_result["is_complete"]:
        nlp_score = round(
            sum(t["answer_score"] for t in transcript) / len(transcript), 2
        )
        contextual_score = round(
            sum(t["contextual_score"] for t in transcript) / len(transcript), 2
        )
        emotion_score = smooth_emotion_scores(application.get("emotion_logs") or [])
        final_score = calculate_final_score(nlp_score, emotion_score, contextual_score)
        feedback_summary = generate_feedback_summary(
            job_description=job["description"] if job else "",
            transcript=transcript,
            nlp_score=nlp_score,
            emotion_score=emotion_score,
            contextual_score=contextual_score,
            final_score=final_score,
        )
        updates.update({
            "status": "completed",
            "nlp_score": nlp_score,
            "emotion_score": emotion_score,
            "contextual_score": contextual_score,
            "final_score": final_score,
            "feedback_summary": feedback_summary,
        })

    update_application(application_id, updates)
    return jsonify(turn_result)


@app.route("/api/interview/<application_id>/live-turn", methods=["POST"])
@login_required(role="candidate")
def api_interview_live_turn(application_id: str):
    """Main voice-to-voice (and text fallback) interview turn using Gemini Live API (gemini-4-live)."""
    application = get_application_by_id(application_id)
    if not application or application["candidate_id"] != session["user_id"]:
        return jsonify({"error": "Unauthorized"}), 403

    data = request.get_json(silent=True) or {}
    pcm_b64 = data.get("audio_pcm_b64")
    text_input = str(data.get("text", "")).strip() or None
    if not pcm_b64 and not text_input:
        return jsonify({"error": "Missing audio_pcm_b64 or text"}), 400

    job = get_job_by_id(application["job_id"])
    transcript: list[dict[str, Any]] = application.get("transcript") or []
    turn_number = len(transcript) + 1

    system_instruction = (
        "Concise technical interviewer; replies under 35 words. After the answer, state one specific "
        "gap or unclear point (or one strength if complete), then ask one new, focused question. "
        "No invented gaps or multipart questions. On turn 6, thank the candidate and end without a question. "
        f"Role: {job['title'] if job else 'Software Engineer'}. "
        f"JD: {(job['description'] if job else '')[:1200]}. "
        f"Resume: {(application.get('resume_text') or '')[:800]}. "
        f"Turn: {turn_number}/6."
    )

    result = run_live_voice_turn(
        pcm_16k_b64=pcm_b64,
        text_prompt=text_input,
        system_instruction=system_instruction,
    )
    user_text = text_input or result.get("transcript") or "(Spoken response)"
    ai_text = result.get("ai_transcript") or ""
    is_complete = turn_number >= 6

    transcript.append({
        "question_count": turn_number,
        "question_strategy": "live_vad",
        "answer": user_text,
        "next_question": ai_text,
    })

    updates: dict[str, Any] = {"transcript": transcript}
    if is_complete:
        emotion_score = smooth_emotion_scores(application.get("emotion_logs") or [])
        nlp_score = 75.0
        contextual_score = 75.0
        final_score = calculate_final_score(nlp_score, emotion_score, contextual_score)
        feedback_summary = generate_feedback_summary(
            job_description=job["description"] if job else "",
            transcript=transcript,
            nlp_score=nlp_score,
            emotion_score=emotion_score,
            contextual_score=contextual_score,
            final_score=final_score,
        )
        updates.update({
            "status": "completed",
            "nlp_score": nlp_score,
            "emotion_score": emotion_score,
            "contextual_score": contextual_score,
            "final_score": final_score,
            "feedback_summary": feedback_summary,
        })

    update_application(application_id, updates)

    return jsonify({
        "transcript": user_text,
        "ai_transcript": ai_text,
        "audio_wav_b64": result.get("audio_wav_b64", ""),
        "is_complete": is_complete,
    })


@app.route("/api/analyze-emotion", methods=["POST"])
@login_required(role="candidate")
def api_analyze_emotion():
    data = request.get_json(silent=True) or {}
    application_id = data.get("application_id")
    image_b64 = data.get("frame") or data.get("image", "")

    if not application_id or not image_b64:
        return jsonify({"error": "Missing application_id or image"}), 400

    result = analyze_emotion_frame(image_b64)

    application = get_application_by_id(application_id)
    if application and application["candidate_id"] == session["user_id"]:
        logs: list[dict[str, Any]] = application.get("emotion_logs") or []
        smoothed = rolling_smooth_score(logs, result["emotion_score"], window=3)
        logs.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dominant_emotion": result["dominant_emotion"],
            "frame_score": result["emotion_score"],
            "emotion_score": smoothed,
        })
        update_application(application_id, {"emotion_logs": logs})
        result["emotion_score"] = smoothed

    return jsonify(result)


@app.route("/live-voice-test")
def live_voice_test_page():
    """Dedicated page to test Gemini Live API voice-to-voice."""
    return render_template("live_voice_test.html")


@app.route("/api/live-voice-test", methods=["POST"])
def api_live_voice_test():
    """Experimental endpoint to test Gemini Live API voice-to-voice & live transcription."""
    data = request.get_json(silent=True) or {}
    pcm_b64 = data.get("audio_pcm_b64")
    text_prompt = data.get("text")

    if not pcm_b64 and not text_prompt:
        return jsonify({"error": "Provide audio_pcm_b64 or text"}), 400

    try:
        result = run_live_voice_turn(pcm_16k_b64=pcm_b64, text_prompt=text_prompt)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    if os.environ.get("WERKZEUG_RUN_MAIN") == "true" or not app.debug:
        start_ws_server(host=LIVE_VOICE_WS_HOST, port=LIVE_VOICE_WS_PORT)
    app.run(
        host=FLASK_HOST,
        port=FLASK_PORT,
        debug=os.getenv("FLASK_DEBUG", "false").lower() == "true",
        threaded=True,
    )
