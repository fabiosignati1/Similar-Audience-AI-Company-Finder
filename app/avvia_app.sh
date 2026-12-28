#!/usr/bin/env bash
# Avvio dell'app Similar Audience su macOS e Linux:  bash avvia_app.sh
# La prima volta crea l'ambiente Python e installa le dipendenze.
# Senza i dati originali prepara una demo con aziende inventate (nessuna chiave richiesta).
set -e
cd "$(dirname "$0")"
PY=".venv/bin/python"

[ -x "$PY" ] || { echo "Creo l'ambiente virtuale (.venv)..."; python3 -m venv .venv; }

if ! "$PY" -c "import streamlit, dotenv, qdrant_client, sentence_transformers" 2>/dev/null; then
    echo "Installo le dipendenze (solo la prima volta)..."
    "$PY" -m pip install -r requirements.txt
fi

if [ ! -f embeddings.npz ] && [ ! -f demo_data/embeddings.npz ]; then
    echo "Dati originali assenti: preparo la demo con aziende inventate..."
    "$PY" make_demo_data.py
fi

echo "Apri nel browser http://localhost:8501  (Ctrl+C per fermarla)"
exec "$PY" -m streamlit run app.py
