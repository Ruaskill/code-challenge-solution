FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1
ENV TRANSFORMERS_OFFLINE=1
ENV HF_HOME=/root/.cache/huggingface

RUN pip install --no-cache-dir \
    torch torchvision --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir \
    transformers \
    Pillow \
    numpy \
    scikit-learn \
    imagehash

COPY models /root/.cache/huggingface/hub

WORKDIR /app
COPY dynamic-time-stages.py .

CMD ["python", "dynamic-time-stages.py"]