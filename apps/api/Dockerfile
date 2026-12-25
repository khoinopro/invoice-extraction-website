FROM python:3.11-slim

WORKDIR /app
COPY packages/schema /app/packages/schema
COPY apps/api /app/apps/api

RUN pip install --no-cache-dir -e /app/packages/schema -e /app/apps/api

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
