FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    TF_CPP_MIN_LOG_LEVEL=2 TFHUB_CACHE_DIR=/home/user/.cache/tfhub
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt \
    # keras-tcn's metadata wrongly pulls in tensorflow-macos, so skip its deps
    && pip install --no-cache-dir --user --no-deps keras-tcn==3.5.7

COPY --chown=user . .

EXPOSE 7860
# 1 worker so TensorFlow loads once; threads handle concurrent visitors
CMD ["gunicorn", "app:app", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "4", "--timeout", "120"]
