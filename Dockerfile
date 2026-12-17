FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/app/data

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py ./
COPY scrape ./scrape
COPY vector_upload ./vector_upload
COPY assistant ./assistant
COPY scripts ./scripts

RUN mkdir -p /app/data/raw /app/data/markdown /app/data/logs

VOLUME ["/app/data"]

# Supports both `docker run -e API_KEY=... <image>` and `docker run -e API_KEY=... <image> main.py`
ENTRYPOINT ["python"]
CMD ["main.py"]
