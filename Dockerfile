FROM python:3.11-slim

WORKDIR /app

# Service dependencies only (no PyTorch: the model runs with ONNX Runtime)
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# Code and trained model
COPY telemetry.py predict.py ./
COPY models/ models/

EXPOSE 9696

# Render sets $PORT; locally the default 9696 is used
CMD ["sh", "-c", "uvicorn predict:app --host 0.0.0.0 --port ${PORT:-9696}"]
