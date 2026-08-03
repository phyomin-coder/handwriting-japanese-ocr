FROM python:3.10-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# -----------------------------------
# System dependencies
# -----------------------------------
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        git \
        curl \
        wget \
        ca-certificates \
        libgomp1 \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libfontconfig1 \
        libfreetype6 \
        libjpeg62-turbo \
        libpng16-16 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*


# -----------------------------------
# Upgrade Python tools
# -----------------------------------
RUN python -m pip install --upgrade \
    pip \
    setuptools \
    wheel


# -----------------------------------
# Install Python dependencies
# -----------------------------------
COPY requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir \
    -r /app/requirements.txt


# -----------------------------------
# Copy application source
# -----------------------------------
COPY . /app


# -----------------------------------
# FastAPI port
# -----------------------------------
EXPOSE 5000


# -----------------------------------
# Start API
# -----------------------------------
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","5000"]