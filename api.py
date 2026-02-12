from fastapi import FastAPI, APIRouter, status, Body, HTTPException, Header, Query
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from typing import Dict, Any, List, Optional
from environs import Env
from pymongo import ASCENDING
from main import main, db, COLLECTION_NAME
import asyncio
from pathlib import Path
import re


env = Env()
env.read_env()
API_KEY = env.str("API_KEY")

SESSION_ID_REGEX = re.compile(r"^[a-z]{5}-[a-z]{5}-[a-z]{6}$")


app = FastAPI(title="HoneyPot API", version="1.0.0")
router = APIRouter(prefix='/honeypot/v1')


# session storage
conversation_sessions: Dict[str, dict] = {}


@app.get("/", include_in_schema=False)
async def serve_index():
    """Serve the honeypot web UI."""
    index_path = Path(__file__).resolve().parent / "index.html"
    return FileResponse(index_path)


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    """Avoid 404 for browser favicon requests; no icon served."""
    return Response(status_code=204)


# Mount static files for assets
app.mount("/assets", StaticFiles(directory="assets"), name="assets")

# Request model
class MessageRequest(BaseModel):
    sessionId: str 
    message: dict 
    conversationHistory: Optional[List[dict]] | None
    metadata: Optional[Dict[str,Any]] | None

# Response Model
class ExtractionResponse(BaseModel):
    session_id : str
    scam_detected:bool
    extracted_data: dict 
    agent_notes: str 
    total_messages: int


# allowing CORS method
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def verify_api_key(x_api_key:str):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API Key")
    return x_api_key


def validate_session_id(session_id: str):
    if not SESSION_ID_REGEX.fullmatch(session_id or ""):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid session ID format")
    return session_id


@router.get('/')
async def root(x_api_key:str=Header(..., alias='x-api-key')):
    verify_api_key(x_api_key)
    return {"response": "Welcome, to honeypot system"}

@router.post('/chat',response_model=ExtractionResponse)
async def extract_honeypot_data(request:MessageRequest,x_api_key:str=Header(..., alias='x-api-key')):
    """Runs the loop executor for the honeypot chatbot API."""

    try:
        # Verify API key
        verify_api_key(x_api_key)
        validate_session_id(request.sessionId)

        # call the main function with the extracted data
        user_message = request.message["text"]
        session_id = request.sessionId

        response =  await asyncio.get_event_loop().run_in_executor(None, main, user_message, session_id)
        return JSONResponse(content=response, status_code=status.HTTP_200_OK)
    except Exception as e:
        print(f"Error occured due to {e}")
        return JSONResponse(content="Currently not available")


@router.get("/history")
async def get_chat_history(
    sessionId: str = Query(..., alias="sessionId"),
    x_api_key: str = Header(..., alias="x-api-key"),
):
    """
    Fetch chat history for a given session from MongoDB.
    """
    verify_api_key(x_api_key)
    validate_session_id(sessionId)

    coll = db[COLLECTION_NAME]  # typically 'chat_histories'

    try:
        cursor = coll.find({"sessionId": sessionId}).sort("timestamp", ASCENDING)
        messages: List[Dict[str, Any]] = []

        for doc in cursor:
            sender = doc.get("sender") or doc.get("role") or "scammer"
            # Normalize sender values
            if sender in ("user", "human"):
                sender = "scammer"
            elif sender in ("assistant", "ai", "bot"):
                sender = "agent"

            text = doc.get("text") or doc.get("content") or ""
            timestamp = doc.get("timestamp")
            if timestamp:
                timestamp = str(timestamp)

            messages.append(
                {
                    "sender": sender,
                    "text": text,
                    "timestamp": timestamp,
                }
            )

        if not messages:
            return {
                "status": "not_found",
                "sessionId": sessionId,
                "messages": [],
            }

        return {
            "status": "success",
            "sessionId": sessionId,
            "messages": messages,
        }
    except Exception as e:
        print(f"Error fetching history for session {sessionId}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fetch chat history",
        )


@router.get("/session-metadata")
async def get_session_metadata(
    sessionId: str = Query(..., alias="sessionId"),
    x_api_key: str = Header(..., alias="x-api-key"),
):
    """
    Fetch session-level metadata to hydrate the intelligence panel.
    """
    verify_api_key(x_api_key)
    validate_session_id(sessionId)

    coll = db["session_metadata"]

    try:
        doc = coll.find_one({"session_id": sessionId})
        if not doc:
            return {
                "status": "not_found",
                "sessionId": sessionId,
                "metadata": {},
            }

        extracted = doc.get("extracted_data", {}) or {}

        detected_entities = {
            "urls": extracted.get("phishingLinks", []) or [],
            "phone_numbers": extracted.get("phoneNumbers", []) or [],
            "upi_ids": extracted.get("upiIds", []) or [],
        }

        # If there is no extracted intelligence at all, treat as no metadata
        if not any(
            [
                detected_entities["urls"],
                detected_entities["phone_numbers"],
                detected_entities["upi_ids"],
            ]
        ):
            return {
                "status": "not_found",
                "sessionId": sessionId,
                "metadata": {},
            }

        # Basic risk signal inference if not already present
        risk_signals = doc.get("risk_signals") or []
        if not risk_signals:
            if detected_entities["urls"]:
                risk_signals.append("phishing")
            if detected_entities["phone_numbers"] or detected_entities["upi_ids"]:
                risk_signals.append("impersonation")

        metadata = {
            "channel": "SMS",
            "language": "English",
            "locale": "IN",
            "detected_entities": detected_entities,
            "risk_signals": list(set(risk_signals)),
        }

        return {
            "status": "success",
            "sessionId": sessionId,
            "metadata": metadata,
        }
    except Exception as e:
        print(f"Error fetching session metadata for {sessionId}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fetch session metadata",
        )


app.include_router(router)