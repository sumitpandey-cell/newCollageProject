FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/app \
    TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app \
    && useradd --system --gid app --home-dir /home/app --create-home app \
    && mkdir -p /home/app/.deepface \
    && chown -R app:app /home/app

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY --chown=app:app app.py ./
COPY --chown=app:app services ./services
COPY --chown=app:app templates ./templates
COPY --chown=app:app public ./public

USER app

EXPOSE 5000 5001

CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-${FLASK_PORT:-5000}} --worker-class gthread --workers 1 --threads 8 app:app"]
