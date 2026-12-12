FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ENABLE_RECORDER=false

# Create non-root user (UID 1000) required by Hugging Face Spaces
RUN useradd -m -u 1000 user

WORKDIR /app

# Install lean runtime-only dependencies
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

# Copy only runtime code and template assets owned by non-root user
COPY --chown=user:user app/ ./app/
COPY --chown=user:user src/ ./src/
COPY --chown=user:user data/hiragana_map.json ./data/hiragana_map.json
COPY --chown=user:user data/templates/ ./data/templates/

USER user

EXPOSE 7860

CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "2", "--threads", "2", "app.demo:app"]
