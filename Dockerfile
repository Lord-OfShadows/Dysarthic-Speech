# REST API image. Works on any container host with >= 2 GB RAM
# (Hugging Face Docker Space, Cloud Run, Railway, a VM...).
#   docker build -t dysarthria-api .
#   docker run -p 7860:7860 -e DYSARTHRIA_MODEL=<hf-user>/dysarthria-hubert-lora dysarthria-api
FROM python:3.11-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"

# Bake the frozen HuBERT base weights into the image so cold starts don't download them.
ENV HF_HOME=/app/.cache/huggingface PORT=7860
RUN python -c "from transformers import HubertModel, Wav2Vec2FeatureExtractor as F; \
HubertModel.from_pretrained('facebook/hubert-base-ls960'); F.from_pretrained('facebook/hubert-base-ls960')"

RUN useradd -m -u 1000 app && chown -R app /app
USER app
EXPOSE 7860
CMD ["sh", "-c", "dysarthria-detect serve --port ${PORT}"]
