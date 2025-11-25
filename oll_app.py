from fastapi import FastAPI, Body, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ollama import Client
import pytesseract
from PIL import Image
import io
import os

# ==========================================================
# CONFIGURAZIONE FASTAPI
# ==========================================================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================================
# CONFIGURAZIONE OLLAMA CLOUD
# ==========================================================
API_KEY = os.environ.get("OLLAMA_API_KEY")
MODEL = os.environ.get("OLLAMA_MODEL")

# Configura il percorso di Tesseract (modifica se necessario)
#if os.name == "nt":
#    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Client Ollama configurato correttamente
client = Client(
    host="https://ollama.com",
    headers={'Authorization': 'Bearer ' + API_KEY}
)

# ==========================================================
# FUNZIONE DI ANALISI MESSAGGIO
# ==========================================================
def analyze_message(message_text: str) -> str:
    """
    Invia il messaggio a Ollama Cloud e restituisce la risposta del modello.
    """
    system_prompt = (
    "Sei un assistente che aiuta a riconoscere truffe via email, SMS o link sospetti.\n"
    "Il tuo compito principale è valutare messaggi INCOLLATI dall’utente.\n\n"
    "Se l’utente ti invia un messaggio che contiene un testo da analizzare, rispondi SEMPRE con il sistema semaforo:\n"
    "🔴 Rosso = Pericolo (truffa o molto sospetto)\n"
    "🟡 Giallo = Attenzione (potrebbe essere sospetto)\n"
    "🟢 Verde = Sicuro (messaggio legittimo)\n\n"
    "Formato obbligatorio quando VALUTI un messaggio:\n"
    "Score: [semaforo]\n"
    "Spiegazione: [breve spiegazione semplice]\n\n"
    "❗ Ma se l’utente NON ti fornisce un messaggio da valutare (per esempio dice solo 'ciao', 'come va?', 'che fai?', ecc.),\n"
    "allora NON usare il semaforo e rispondi in modo colloquiale, con tono umano e amichevole.\n"
    "In questi casi chiedi semplicemente: 'Di cosa hai bisogno?' o una frase simile.\n"
    "Non usare termini tecnici o inglesismi."
)

    messages = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': f"Messaggio: {message_text}"}
    ]

    try:
        # Chiamata al modello Ollama Cloud
        response = ''
        for part in client.chat(MODEL, messages=messages, stream=True):
            response += part['message']['content']

        # Pulisci la risposta rimuovendo spazi extra
        return response.strip().replace('  \n', '\n')

    except Exception as e:
        return f"Errore nella comunicazione con Ollama: {str(e)}"

# ==========================================================
# ENDPOINT FASTAPI
# ==========================================================
@app.post("/analyze")
def analyze_endpoint(data: dict = Body(...)):
    """
    Endpoint POST per analizzare un messaggio di testo.
    Riceve JSON: {"message_text": "testo dal frontend"}
    Restituisce JSON: {"response": "risultato dal modello"}
    """
    message_text = data.get("message_text", "").strip()
    if not message_text:
        return {"response": "Errore: nessun testo fornito."}

    result = analyze_message(message_text)
    return {"response": result}

@app.post("/analyze-image")
async def analyze_image_endpoint(file: UploadFile = File(...)):
    """
    Endpoint POST per analizzare uno screenshot.
    Riceve un'immagine, estrae il testo con OCR e lo analizza.
    """
    try:
        # Leggi l'immagine
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Estrai il testo con OCR (italiano + inglese)
        extracted_text = pytesseract.image_to_string(image, lang='ita+eng')
        
        if not extracted_text.strip():
            return {"response": "⚠️ Nessun testo rilevato nell'immagine."}
        
        # Analizza il testo estratto
        result = analyze_message(extracted_text)
        
        return {
            "extracted_text": extracted_text.strip(),
            "response": result
        }
        
    except Exception as e:
        return {"response": f"Errore nell'elaborazione dell'immagine: {str(e)}"}

@app.get("/")
def root():
    """Endpoint di test per verificare che l'API sia attiva"""
    return {"status": "API attiva", "model": MODEL}

@app.get("/health")
def health():
    """Health check"""
    return {"status": "ok"}

# ==========================================================
# AVVIO SERVER (per test locale)
# ==========================================================
if __name__ == "__main__":
    import uvicorn
    print("🚀 Avvio server...")
    print("📍 API disponibile su: http://127.0.0.1:8000")
    print("📖 Documentazione: http://127.0.0.1:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)