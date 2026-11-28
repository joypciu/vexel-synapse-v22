FROM python:3.11-slim
WORKDIR /app
COPY requirements_pc.txt .
RUN pip install --no-cache-dir -r requirements_pc.txt
COPY . .
RUN pip install --no-cache-dir --no-deps dist/vexel_synapse-22.0.0-py3-none-any.whl
EXPOSE 7860
CMD ["python", "run_vexel_ui.py", "--device", "cpu_first", "--host", "0.0.0.0", "--port", "7860"]
