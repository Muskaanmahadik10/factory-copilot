FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -m factory_copilot.data.build && python -m factory_copilot.analytics.train
EXPOSE 8000 8501
# API by default; `docker run ... streamlit run dashboard/app.py --server.address 0.0.0.0` for the dashboard
CMD ["uvicorn", "factory_copilot.api:app", "--host", "0.0.0.0", "--port", "8000"]
