from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
import os
import logging

from chatbot import predict, get_response

logger = logging.getLogger("mining_api")
handler = logging.StreamHandler()
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)
logger.setLevel(logging.INFO)

app = FastAPI(title="Mining NLP Chatbot")

# Allow local dev UI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE = os.path.dirname(__file__)
STATIC_DIR = os.path.join(BASE, "static")
if os.path.exists(STATIC_DIR):
    # Mount static files at /static to avoid shadowing API routes like /chat
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def root():
    """Serve the demo UI if available, otherwise return a simple JSON health object.

    Using response_class=FileResponse in the decorator can cause runtime issues when
    returning a JSON object, so choose the response type dynamically here.
    """
    index = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index):
        return FileResponse(index)
    return JSONResponse({"status": "ok"})

class Message(BaseModel):
    text: str


@app.post("/chat")
async def chat(msg: Message):
    try:
        tag = predict(msg.text)
        out = get_response(tag, msg.text)
        return out
    except Exception as e:
        logger.exception("Error handling chat request: %s", e)
        # return a safe error for clients
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/health")
def health():
    return {"status": "ok"}
