-- Supabase PostgreSQL Schema for AI-Based Virtual Interviewer System
-- Run this script in your Supabase SQL Editor to initialize the database tables.

-- 1. Users table
CREATE TABLE IF NOT EXISTS users (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name text NOT NULL,
    email text UNIQUE NOT NULL,
    password_hash text NOT NULL,
    role text NOT NULL CHECK (role IN ('hr', 'candidate')),
    matched_jobs jsonb DEFAULT '[]'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Run this if your users table already exists:
ALTER TABLE users ADD COLUMN IF NOT EXISTS matched_jobs jsonb DEFAULT '[]'::jsonb;

-- 2. Jobs table
CREATE TABLE IF NOT EXISTS jobs (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    hr_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title text NOT NULL,
    description text NOT NULL,
    skills text NOT NULL,
    min_match_score int NOT NULL DEFAULT 70,
    auto_invite boolean NOT NULL DEFAULT true,
    is_active boolean NOT NULL DEFAULT true,
    created_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE jobs ADD COLUMN IF NOT EXISTS is_active boolean NOT NULL DEFAULT true;

-- 3. Applications table
CREATE TABLE IF NOT EXISTS applications (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    candidate_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    job_id uuid NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    resume_url text,
    resume_text text,
    match_score float,
    status text NOT NULL DEFAULT 'pending_hr' CHECK (
        status IN ('pending_hr', 'eligible', 'in_progress', 'completed', 'shortlisted', 'rejected')
    ),
    transcript jsonb DEFAULT '[]'::jsonb,
    emotion_logs jsonb DEFAULT '[]'::jsonb,
    nlp_score float,
    emotion_score float,
    contextual_score float,
    final_score float,
    feedback_summary jsonb DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- 4. Candidate Resume table
CREATE TABLE IF NOT EXISTS candidate_resume (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    candidate_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    file_name text NOT NULL,
    resume_url text,
    raw_text text NOT NULL,
    parsed_data jsonb DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);
