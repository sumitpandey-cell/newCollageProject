# Arjunai

## Run with Docker

1. Copy `.env.example` to `.env` and set your Supabase URL/key, Gemini API key, and a long random `FLASK_SECRET_KEY`.
2. Build and start the app:

   ```sh
   docker compose up --build
   ```

3. Open `http://localhost:5000`. The app uses port `5001` for the live interview WebSocket bridge; both ports must be reachable by the browser.

Production runs Flask through Gunicorn with one threaded worker so the in-process WebSocket bridge has a single listener. `/health` responds with HTTP 200 to GET and HEAD requests and is excluded from WebSocket startup. Configure Render's health check path as `/health`.

The Compose setup does not copy `.env` into the image. DeepFace model downloads are persisted in the `deepface_models` volume. Apply `schema.sql` to your Supabase project before using the app.
