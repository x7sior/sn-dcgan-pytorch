# готовый Linux с Python
FROM python:3.12-slim
WORKDIR /app

# CPU-сборка PyTorch
COPY inference/requirements-torch.txt inference/
RUN pip install --no-cache-dir -r inference/requirements-torch.txt

# остальные зависимости
COPY inference/requirements.txt inference/
RUN pip install --no-cache-dir -r inference/requirements.txt

# веса
COPY inference/weights/generator.pt inference/weights/

# код
COPY inference/app.py inference/generate.py inference/

EXPOSE 8000
LABEL org.opencontainers.image.source="https://github.com/x7sior/sn-dcgan-pytorch"
CMD ["uvicorn", "inference.app:app", "--host", "0.0.0.0", "--port", "8000"]
