FROM python:3.11-slim
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
USER app
EXPOSE 8000
CMD ["uvicorn", "support_agent.app:app", "--host", "0.0.0.0", "--port", "8000"]
