FROM python:3.13-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY scripts/ ./scripts/
RUN pip install --no-cache-dir --no-deps .

ENV STREAMGUARD_MODE=distributed
EXPOSE 8000

CMD ["uvicorn", "streamguard.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
