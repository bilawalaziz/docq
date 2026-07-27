FROM python:3.12-slim
WORKDIR /app
COPY requirements-heavy.txt .
RUN pip install --no-cache-dir -r requirements-heavy.txt

# Now install light packages – only re-runs if requirements-light.txt changes
COPY requirements-light.txt .
RUN pip install --no-cache-dir -r requirements-light.txt
#COPY requirements.txt .
#RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PYTHONPATH=/app
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]