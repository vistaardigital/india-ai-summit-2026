from main import main 
from fastapi import FastAPI, APIRouter, status, Body, HTTPException, Header
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import Dict,Any,List, Optional
from environs import Env
import asyncio


env = Env()
env.read_env()
API_KEY = env.str("API_KEY")


app = FastAPI(title="HoneyPot API", version="1.0.0")
router = APIRouter(prefix='/honeypot/v1')


# session storage
conversation_sessions: Dict[str,dict] = {}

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

        # call the main function with the extracted data
        user_message = request.message["text"]
        print(user_message)
        session_id = request.sessionId
        response =  await asyncio.get_event_loop().run_in_executor(None, main, user_message, session_id)
        return JSONResponse(content=response, status_code=status.HTTP_200_OK)
    except Exception as e:
        print(f"Error occured due to {e}")
        return JSONResponse(content="Currently not available")


app.include_router(router)