"""Supabase client initialization and database helper functions."""

import os
from typing import Any, Optional

from dotenv import load_dotenv
from supabase import Client, create_client

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
if SUPABASE_URL.endswith("/rest/v1"):
    SUPABASE_URL = SUPABASE_URL[: -len("/rest/v1")]

SUPABASE_KEY = (
    os.getenv("SUPABASE_KEY")
    or os.getenv("SUPABASE_API_KEY")
    or os.getenv("SUPABASE_SCECRET_KEY")
    or ""
).strip()

_supabase_client: Optional[Client] = None


def get_supabase_client() -> Client:
    """Return a singleton Supabase client initialized from environment variables."""
    global _supabase_client
    if _supabase_client is None:
        if not SUPABASE_URL or not SUPABASE_KEY:
            raise ValueError(
                "SUPABASE_URL and SUPABASE_KEY must be set in the .env file."
            )
        _supabase_client = create_client(SUPABASE_URL, SUPABASE_KEY)
    return _supabase_client


# --- User Helpers ---

def create_user(name: str, email: str, password_hash: str, role: str) -> dict[str, Any]:
    """Insert a new user (hr or candidate) and return the created record."""
    client = get_supabase_client()
    response = (
        client.table("users")
        .insert({
            "name": name,
            "email": email,
            "password_hash": password_hash,
            "role": role,
        })
        .execute()
    )
    return response.data[0]


def get_user_by_email(email: str) -> Optional[dict[str, Any]]:
    """Fetch a user by email, or return None if not found."""
    client = get_supabase_client()
    response = client.table("users").select("*").eq("email", email).limit(1).execute()
    return response.data[0] if response.data else None


def get_user_by_id(user_id: str) -> Optional[dict[str, Any]]:
    """Fetch a user by UUID, or return None if not found."""
    client = get_supabase_client()
    response = client.table("users").select("*").eq("id", user_id).limit(1).execute()
    return response.data[0] if response.data else None


def update_user_matched_jobs(user_id: str, matched_jobs: list[dict[str, Any]]) -> dict[str, Any]:
    """Store matched jobs JSONB array on the user record."""
    client = get_supabase_client()
    response = (
        client.table("users")
        .update({"matched_jobs": matched_jobs})
        .eq("id", user_id)
        .execute()
    )
    return response.data[0]


# --- Job Helpers ---

def create_job(
    hr_id: str,
    title: str,
    description: str,
    skills: str,
    min_match_score: int = 70,
    auto_invite: bool = True,
) -> dict[str, Any]:
    """Create a new job posting and return the created record."""
    client = get_supabase_client()
    response = (
        client.table("jobs")
        .insert({
            "hr_id": hr_id,
            "title": title,
            "description": description,
            "skills": skills,
            "min_match_score": min_match_score,
            "auto_invite": auto_invite,
            "is_active": True,
        })
        .execute()
    )
    return response.data[0]


def get_all_jobs() -> list[dict[str, Any]]:
    """Return all job postings ordered by newest first."""
    client = get_supabase_client()
    response = (
        client.table("jobs")
        .select("*")
        .order("created_at", desc=True)
        .execute()
    )
    return response.data


def get_active_jobs() -> list[dict[str, Any]]:
    """Return active job postings ordered by newest first."""
    client = get_supabase_client()
    response = (
        client.table("jobs")
        .select("*")
        .eq("is_active", True)
        .order("created_at", desc=True)
        .execute()
    )
    return response.data


def get_jobs_by_hr(hr_id: str) -> list[dict[str, Any]]:
    """Return all job postings created by a specific HR user."""
    client = get_supabase_client()
    response = (
        client.table("jobs")
        .select("*")
        .eq("hr_id", hr_id)
        .order("created_at", desc=True)
        .execute()
    )
    return response.data


def set_job_active(job_id: str, hr_id: str, is_active: bool) -> dict[str, Any]:
    """Set a job's active state, restricted to the HR user who owns it."""
    client = get_supabase_client()
    response = (
        client.table("jobs")
        .update({"is_active": is_active})
        .eq("id", job_id)
        .eq("hr_id", hr_id)
        .execute()
    )
    return response.data[0]


def get_job_by_id(job_id: str) -> Optional[dict[str, Any]]:
    """Fetch a single job by UUID."""
    client = get_supabase_client()
    response = client.table("jobs").select("*").eq("id", job_id).limit(1).execute()
    return response.data[0] if response.data else None


# --- Application Helpers ---

def create_application(
    candidate_id: str,
    job_id: str,
    resume_url: Optional[str],
    resume_text: str,
    match_score: float,
    status: str = "pending_hr",
) -> dict[str, Any]:
    """Create a new candidate application and return the created record."""
    client = get_supabase_client()
    response = (
        client.table("applications")
        .insert({
            "candidate_id": candidate_id,
            "job_id": job_id,
            "resume_url": resume_url,
            "resume_text": resume_text,
            "match_score": match_score,
            "status": status,
        })
        .execute()
    )
    return response.data[0]


def get_application_by_id(application_id: str) -> Optional[dict[str, Any]]:
    """Fetch a single application by UUID."""
    client = get_supabase_client()
    response = (
        client.table("applications")
        .select("*")
        .eq("id", application_id)
        .limit(1)
        .execute()
    )
    return response.data[0] if response.data else None


def get_applications_by_candidate(candidate_id: str) -> list[dict[str, Any]]:
    """Return all applications for a candidate, joined with job details."""
    client = get_supabase_client()
    response = (
        client.table("applications")
        .select("*, jobs(*)")
        .eq("candidate_id", candidate_id)
        .order("created_at", desc=True)
        .execute()
    )
    return response.data


def get_applications_by_job(job_id: str) -> list[dict[str, Any]]:
    """Return all applications for a job, joined with candidate details."""
    client = get_supabase_client()
    response = (
        client.table("applications")
        .select("*, users(id, name, email)")
        .eq("job_id", job_id)
        .order("final_score", desc=True)
        .execute()
    )
    return response.data


def update_application(application_id: str, updates: dict[str, Any]) -> dict[str, Any]:
    """Update fields on an application record and return the updated row."""
    client = get_supabase_client()
    response = (
        client.table("applications")
        .update(updates)
        .eq("id", application_id)
        .execute()
    )
    return response.data[0]


def delete_application(application_id: str) -> None:
    """Delete an application record."""
    client = get_supabase_client()
    client.table("applications").delete().eq("id", application_id).execute()


# --- Storage Helpers ---

def upload_resume(
    file_bytes: bytes,
    file_path: str,
    bucket_name: str = "resumes",
    content_type: str = "application/pdf",
) -> str:
    """Upload a resume file to Supabase Storage and return its public URL."""
    client = get_supabase_client()
    client.storage.from_(bucket_name).upload(
        path=file_path,
        file=file_bytes,
        file_options={"content-type": content_type, "upsert": "true"},
    )
    return client.storage.from_(bucket_name).get_public_url(file_path)


# --- Candidate Resume Helpers ---

def save_candidate_resume(
    candidate_id: str,
    file_name: str,
    raw_text: str,
    resume_url: Optional[str] = None,
    parsed_data: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Save a parsed candidate resume record to the candidate_resume table."""
    client = get_supabase_client()
    response = (
        client.table("candidate_resume")
        .insert({
            "candidate_id": candidate_id,
            "file_name": file_name,
            "resume_url": resume_url,
            "raw_text": raw_text,
            "parsed_data": parsed_data or {},
        })
        .execute()
    )
    return response.data[0]


def get_candidate_resume(candidate_id: str) -> Optional[dict[str, Any]]:
    """Fetch the latest parsed resume for a candidate."""
    client = get_supabase_client()
    response = (
        client.table("candidate_resume")
        .select("*")
        .eq("candidate_id", candidate_id)
        .order("created_at", desc=True)
        .limit(1)
        .execute()
    )
    return response.data[0] if response.data else None
