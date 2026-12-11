FROM python:3.10-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir gymnasium numpy pydantic fastapi uvicorn

EXPOSE 8010
CMD ["uvicorn", "long_horizon_lab.api:app", "--host", "0.0.0.0", "--port", "8010"]
