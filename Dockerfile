FROM python:3.12-slim

# Java 17 est requis par Spark
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY recsys ./recsys
COPY api ./api

# Génère les données et calcule les recommandations (moteur NumPy, rapide) :
# l'API a des résultats dès le démarrage.
RUN python -m recsys.generate --out data \
    && python -m recsys.run --engine numpy --no-tune --rank 16 --reg 2.0 --alpha 10.0 --out results > /dev/null

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
