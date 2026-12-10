FROM apify/actor-python:3.12

# Strictly prevent Tesseract OpenMP thread contention on 0.125 vCPU / 512MB RAM containers
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_THREAD_LIMIT=1 \
    TESSDATA_PREFIX=/usr/share/tesseract-ocr/tessdata

# Install ONLY lightweight Tesseract + libzbar0 (NO OpenCV, NO heavy GUI/ML libs)
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libzbar0 \
    curl \
    ca-certificates \
    && mkdir -p /usr/share/tesseract-ocr/tessdata \
    && for lang in eng chi_sim deu fra spa por ita jpn kor rus; do \
        curl -fsSL --retry 3 --retry-delay 2 \
            "https://github.com/tesseract-ocr/tessdata_fast/raw/main/${lang}.traineddata" \
            -o "/usr/share/tesseract-ocr/tessdata/${lang}.traineddata"; \
    done \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /usr/src/app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . ./

RUN python3 -m compileall -q src/

CMD ["python3", "-m", "src"]
