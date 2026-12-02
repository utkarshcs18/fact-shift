# ============================================================
# Fact-Sift  –  Multi-stage Dockerfile (Streamlit)
# ============================================================
# Build:   docker build -t fact-sift .
# Run:     docker run -p 8501:8501 fact-sift
# ============================================================

# ---- Stage 1: builder ----
FROM python:3.12-slim AS builder

WORKDIR /build

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---- Stage 2: runtime ----
FROM python:3.12-slim

LABEL maintainer="fact-sift"
LABEL description="Evidence-based claim verification system"

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY app.py ./
COPY src/ ./src/

# Expose the Streamlit port
EXPOSE 8501

# Run the Streamlit app
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
