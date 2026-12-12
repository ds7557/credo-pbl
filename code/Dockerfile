FROM python:3.12.11-slim
WORKDIR study
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY credo credo
COPY pyproject.toml schedule.yaml .
ENTRYPOINT ["python", "-m", "credo.study"]
CMD ["--help"]
