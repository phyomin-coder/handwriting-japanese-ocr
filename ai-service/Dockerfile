FROM python:3.10-slim

WORKDIR /app

# Set environment variables to prevent Python from buffering stdout and stderr
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# Copy and install dependencies first to leverage Docker layer caching
COPY requirements.txt .
RUN python -m pip install --upgrade pip setuptools wheel \
    && pip install --no-cache-dir -r requirements.txt

# Copy the application code into the container
COPY . .

EXPOSE 5000
# Run the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "5000"]
