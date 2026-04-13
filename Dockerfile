FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-kor \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY extract_gosi.py .
COPY app_gosi.py .
COPY templates/ ./templates/
COPY static/ ./static/

EXPOSE 10000

CMD ["uvicorn", "app_gosi:app", "--host", "0.0.0.0", "--port", "10000"]
