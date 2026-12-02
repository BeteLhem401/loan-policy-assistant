import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai

load_dotenv()  # reads the .env file
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = "gemini-3.5-flash-lite"  # model names change, check the Gemini docs

app = FastAPI(title="Mini RAG")

# CORS: allow the frontend's address to call this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5500", "http://127.0.0.1:5500"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class Question(BaseModel):   # the shape of what the frontend must send
    text: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask(q: Question):
    try:
        response = client.models.generate_content(model=MODEL, contents=q.text)
        return {"answer": response.text}
    except Exception as e:
        # Gemini failed: this is a "bad gateway", not the user's fault
        raise HTTPException(status_code=502, detail=str(e))
    