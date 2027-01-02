FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libgles2 libegl1 libglib2.0-0 libgomp1 libportaudio2 \
    && rm -rf /var/lib/apt/lists/*
ARG VISION_REQUIREMENTS=requirements.txt
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r "${VISION_REQUIREMENTS}" \
    && python -c "import cv2, mediapipe, onnxruntime, ctypes; from pathlib import Path; ctypes.CDLL(str(Path(mediapipe.__file__).parent / 'tasks/c/libmediapipe.so'))"
COPY src/*.py ./src/
RUN mkdir -p /data/snapshots

EXPOSE 8001
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8001"]
