@echo off
REM Avvio dell'app Similar Audience su Windows: doppio click, oppure da riga di comando.
REM La prima volta crea l'ambiente Python e installa le dipendenze.
REM Senza i dati originali prepara una demo con aziende inventate (nessuna chiave richiesta).

cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"

if not exist "%PY%" (
    echo Creo l'ambiente virtuale .venv ...
    python -m venv .venv
)
if not exist "%PY%" (
    echo Python non trovato. Installalo da https://www.python.org e riprova.
    pause
    exit /b 1
)

"%PY%" -c "import streamlit, dotenv, qdrant_client, sentence_transformers" 2>nul
if errorlevel 1 (
    echo Installo le dipendenze, solo la prima volta ...
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Installazione non riuscita.
        pause
        exit /b 1
    )
)

if not exist embeddings.npz if not exist demo_data\embeddings.npz (
    echo Dati originali assenti: preparo la demo con aziende inventate ...
    "%PY%" make_demo_data.py
    if errorlevel 1 (
        echo Preparazione della demo non riuscita.
        pause
        exit /b 1
    )
)

echo Apri nel browser http://localhost:8501  (chiudi questa finestra per fermarla)
"%PY%" -m streamlit run app.py
pause
