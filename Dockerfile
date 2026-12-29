FROM python:3.11-slim
WORKDIR /work
COPY . .
CMD ["python", "experiments/reproduce.py"]
