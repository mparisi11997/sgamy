FROM python:3.13-slim

# Installa Tesseract e dipendenze di sistema
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-ita \
    libtesseract-dev \
    && rm -rf /var/lib/apt/lists/*

# Imposta la directory di lavoro
WORKDIR /app

# Copia i file del progetto
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Esponi la porta (Render usa la variabile PORT)
EXPOSE 10000

# Comando di avvio
CMD ["uvicorn", "oll_app:app", "--host", "0.0.0.0", "--port", "10000"]