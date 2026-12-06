FROM python:3.11-slim
# tesseract is used by the dataset verifier (and its tests)
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY tests ./tests
COPY golden ./golden
RUN pip install --no-cache-dir -e .
CMD ["pytest", "-q"]
