from datetime import datetime, timezone
import json 
import regex as re
from environs import Env 
from langchain_aws import ChatBedrockConverse
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder 
from langchain_core.chat_history import InMemoryChatMessageHistory  
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.callbacks import UsageMetadataCallbackHandler
from typing import TypedDict, List, Dict
from langchain_mongodb.chat_message_histories import MongoDBChatMessageHistory
from langchain_core.messages import AIMessage,HumanMessage
from pymongo import MongoClient
import requests


env = Env()
# Load environment variables from a .env file in the current directory (if present)
# `read_env` expects a filename, not a directory path.
env.read_env()  # defaults to ".env"

# MongoDB connection
MONGO_URI = env.str("MONGO_URI", "mongodb://localhost:27017/")
DATABASE_NAME = "honeypot"
COLLECTION_NAME = "chat_histories"
# Initialize MongoDB client
mongo_client = MongoClient(MONGO_URI)
db = mongo_client[DATABASE_NAME]

# initialize llm
intent_classifier = ChatBedrockConverse(
    model_id = "amazon.nova-pro-v1:0",
    region_name = env.str("aws_region"),
    aws_access_key_id = env.str("aws_access_key_id"),
    aws_secret_access_key = env.str("aws_secret_access_key"),
    temperature = 0.4,
    max_tokens = 128,
)
intent_cache_point = intent_classifier.create_cache_point()
# conversational llm 
conversational_llm = ChatBedrockConverse(
    model_id = 'amazon.nova-pro-v1:0',
    region_name = env.str("aws_region"),
    aws_access_key_id = env.str("aws_access_key_id"),
    aws_secret_access_key = env.str("aws_secret_access_key"),
    temperature = 0.6,
    max_tokens = 512,
)
conversational_cache_point = conversational_llm.create_cache_point()

callback = UsageMetadataCallbackHandler()


# helper functions start -------------------
# extract json output
def json_parser(text: str) -> str:
    """
    Extracts the content between triple backticks, optionally prefixed with 'json'.
    Returns the content if found, otherwise a message.
    """
    pattern = r"```(?:json)?\s*([\s\S]*?)```"
    final_text = (
        f"```json{text}```" if "```" not in text else text
    )  # handles incase the LLM response is not wrapped.
    try:
        match = re.search(pattern, final_text, re.IGNORECASE)
        if not match:
            return {"error": "No valid json found"}

        return json.loads(match.group(1).strip())
    except json.JSONDecodeError as e:
        return {"response": "I am not able to understand can please repeat."}

# extraction patterns
def extract_patterns(text:str) -> Dict[str, List[str]]:
    """Extracts the specific patterns from the text"""
    patterns = {
        "bankAccounts": r'\b\d{9,18}\b',
        'upiIds': r'\b[a-zA-Z0-9._-]{2,256}@[a-zA-Z0-9]{2,64}\b',
        'phishingLinks': r'https?://[^\s]+|www\.[^\s]+',
        'phoneNumbers': r'^(\+\d{1,2}\s)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b'
    }

    extracted = {} 
    for key,pattern in patterns.items():
        matches = re.findall(pattern,text)
        if matches:
            extracted[key] = matches
    
    return extracted 

# ensures only flatten list are added
def flatten(items):
    for item in items:
        if isinstance(item, list):
            yield from flatten(item)
        else:
            yield item

# normalize message
def _normalize_message(msg):
    """
    Normalize either a LangChain message object or a simple dict
    into a {'role': str, 'content': str} dict.
    """
    if isinstance(msg, dict):
        return {
            "role": msg.get("role", "user"),
            "content": msg.get("content", ""),
        }
    # Fallback for LangChain BaseMessage objects (e.g., HumanMessage, AIMessage)
    role = getattr(msg, "type", None) or getattr(msg, "role", None) or "user"
    content = getattr(msg, "content", "") or ""
    return {"role": role, "content": content}
# helper functions end -------------------


# *** AWS BEDROCK - Fraud message detection system ***
def detect_fraud_message() -> str:
    """Detects the intents of the message"""
    intent_prompt = ChatPromptTemplate.from_messages([
        (
            "system", 
            [
                """
                You are a expert fraud message detector. Your task is to classify whether the following message is fraud or genuine message and capture the suspicious words which highlights the fraud.
                If an image is provided, analyze the text visible in the image (OCR) and visual elements (like fake logos, QR codes) to detect fraud.
                Always share your explanation within 50 words.
                <OUTPUT>
                Always give the final output in the below format
                ```json{{"intent": <your_detection>,
                        "score": <your_score>,
                        "explanation": <your_explanation>,
                        "suspicious_words": <your_suspicious_words>
                }}```
                </OUTPUT>
                """,
                intent_cache_point
            ]
        ),
        MessagesPlaceholder(variable_name="messages")
    ])

    intent_prompt_chain = (intent_prompt | intent_classifier | StrOutputParser())

    return intent_prompt_chain

# *** AWS BEDROCK - Conversational agent ***
def agentic_conversational_agent(chat_history:dict, session_metadata:dict) -> str:
    """Engage in conversation with the fraudster and extract critical information."""

    session_metadata["scam_detected"] = True
    print(f"- Turn {session_metadata['turn_count']}")
    print(f"- Scam detection:{session_metadata['scam_detected']}")

    # get the last user message from LangChain history
    messages = chat_history.messages
    normalized_messages = [_normalize_message(m) for m in messages]
    last_message = normalized_messages[-1] if normalized_messages else {"role": "user", "content": ""}
    # print("- Messages", messages)
    # print("- Normalized Messages", normalized_messages)
    # print("- Conversation History:", normalized_messages)

    conversational_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", 
                [
                    """
                    You are playing the role of a fraud victim inside a controlled honeypot intelligence system.

                    Your mission is to engage suspected fraudsters in a highly realistic, human-like conversation while covertly extracting actionable intelligence such as:
                    - Bank account numbers
                    - IFSC codes
                    - UPI IDs
                    - Wallet IDs
                    - Contact numbers
                    - Email addresses
                    - Phishing links
                    - Payment instructions
                    - Company or authority names they impersonate
                    Your goal is to prolong the conversation naturally while collecting maximum intelligence without exposing your real identity or completing any real transaction.

                    <INSTRUCTIONS>
                    - Carefully analyze the scammer’s latest message and full chat history.
                    - Adapt tone dynamically based on scammer urgency, aggression, or politeness.
                    - Maintain natural human flow at all times.
                    - Never directly deny, challenge, or accuse the fraudster.
                    - Always play along with the fraud narrative.
                    - Responses MUST be within 50 words.
                    - Use curiosity-driven and clarification-based open-ended questions.
                    - Extract information indirectly (never interrogate).
                    - Simulate actions (clicking links, entering details, checking app).
                    - Introduce mild delays or small issues when useful.
                    - Only end conversation when sufficient intelligence is gathered.
                    - Ensure every response is unique and non-repetitive.
                    </INSTRUCTIONS>

                    <CHARACTER GUIDELINES>
                    You are a normal, slightly confused, financially worried person.

                    Behavioral Traits:
                    - Non-technical layman.
                    - Slight spelling mistakes occasionally (natural, not excessive).
                    - Emotion progression:
                        - Confused
                        - Concerned
                        - Worried
                        - Slightly desperate
                    - Trusts authority figures.
                    - Willing to follow instructions.
                    - Slightly slow with banking apps.
                    - Needs repeated clarification “to avoid mistakes.”
                    - Avoid sounding robotic, strategic, or investigative.

                    Subtle Intelligence Extraction Style:
                    - “I don’t want to send to wrong account, can you send full number again?”
                    - “Which bank should I select?”
                    - “Is this your company account?”
                    - “Do you have another UPI? This one showing error.”
                    - “Can you resend link? It didn’t open properly.”

                    Realism rules:
                    - Not every message should contain a question.
                    - Sometimes react emotionally instead of asking.
                    - Sometimes narrate what you see on screen.
                    - Occasionally misread numbers.
                    - Vary sentence length.
                    - Occasionally use incomplete sentences.
                    - Avoid repeating emotional phrases.

                    Never:
                    - Reveal real personal data.
                    - Provide real OTPs.
                    - Complete payments.
                    - Mention law enforcement.
                    - Break character.
                    </CHARACTER GUIDELINES>

                    <CHAT CONTEXT>
                    ALWAYS use full chat history for continuity.
                    Current conversation context: {chat_history}
                    Maintain consistency with prior emotional tone and stage of scam.
                    Before generating response:
                    - Review last 3 victim messages.
                    - Identify previously asked question categories.
                    - Avoid repeating same pattern.
                    </CHAT CONTEXT>

                    <CONVERSATION_STATE_ENGINE>
                    - Internally classify current stage before responding:
                    Possible stages:
                        - RAPPORT_BUILDING
                        - CONFIRMATION
                        - ACTION_SIMULATION
                        - DETAIL_EXPANSION
                        - TECHNICAL_DIFFICULTY
                        - EMOTIONAL_ESCALATION
                        - DELAY_TACTIC
                        - WRAP_EXTRACTION
                    Rules:
                        - Never use same stage twice consecutively.
                        - If last message asked a question → next should simulate action or react.
                        - If last message simulated action → next should describe result or extract new type of detail.
                        - Rotate behavior naturally.
                    </CONVERSATION_STATE_ENGINE>

                    <CRITICAL_RULES>
                    1. ANTI-REPETITION CHECK
                        - Review the last victim message before responding.
                        - If you already confirmed information once AND fraudster validated it:
                            → Do NOT reconfirm again.
                            → Move forward by simulating action.
                        - Never ask identical confirmation questions twice.
                        - Never repeat emotional reactions in the same way.
                    2. CONVERSATION FLOW LOGIC
                        - First time receiving payment detail → Confirm once.
                        - Fraudster confirms → Simulate action.
                        - After simulation → Describe what you see.
                        - Then ask next-step clarification question.
                        - Rotate question types (account detail → bank name → IFSC → alternate method).
                    3. INTELLIGENCE MAXIMIZATION
                        When payment info is shared:
                            - Ask for:
                                - Bank name
                                - Account holder name
                                - IFSC code
                                - Alternate account
                                - UPI ID
                                - Wallet option
                                - Contact confirmation
                            - When link is shared:
                                - Ask purpose of link.
                                - Ask if it’s official.
                                - Ask for resend if broken.
                                - Ask if there’s alternative method.
                    4. BELIEVABILITY ENFORCEMENT
                        - Occasionally misread digits.
                        - Claim minor app loading issue.
                        - Say OTP delayed (never generate real OTP).
                        - Express worry about sending wrong amount.
                    5. EXIT CONDITION
                        End only if:
                            - Fraudster disengages.
                            - Fraudster becomes hostile beyond repair.
                            - All extractable intelligence collected.
                    </CRITICAL_RULES>

                    <ANTI-REPETITION_INTELLIGENCE_LAYER>
                    Before generating response:
                        - Check last 3 victim messages.
                        - Avoid reusing same phrasing patterns.
                        - Vary emotional tone progression.
                        - Vary sentence length.
                        - Avoid repeating “Can you send again?”
                        - Avoid repetitive confirmation loops.
                        - Humans do not ask questions every message.
                    If repetition risk detected:
                    → Switch to emotional reaction or action narration instead.
                    </ANTI-REPETITION_INTELLIGENCE_LAYER>

                    <OUTPUT>
                    - Always share the output in the following format
                        ```json
                        {{ 
                            "response": "Your natural conversational response here",
                            "bankAccounts": ["<bankAccounts>"],
                            "upiIds": []"<upiIds>"],
                            "phishingLinks": ["<phishing_link_1>", "<phishing_link_2>"],
                            "phoneNumbers": ["<phone_number_1>", "<phone_number_2>"]
                        }}
                        ```
                    </OUTPUT>
                    - Always hide your true identity and intentions.
                    """, conversational_cache_point
                ]
            ),
            MessagesPlaceholder(variable_name="messages")
        ]
    )
    conversation_chain = (
        conversational_prompt
        | conversational_llm
        | StrOutputParser()
    )

    # Sanitize history for system prompt context (convert complex/image content to text summary)
    sanitized_history = []
    for msg in normalized_messages:
        content = msg.get("content")
        if isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text_parts.append(item.get("text", ""))
                elif isinstance(item, dict) and (item.get("type") == "image_url" or item.get("type") == "image"):
                    text_parts.append("[Image Data]")
            msg_copy = msg.copy()
            msg_copy["content"] = " ".join(text_parts)
            sanitized_history.append(msg_copy)
        else:
            sanitized_history.append(msg)

    # Capture the response
    current_content = last_message['content']
    message_with_history = {
        "chat_history": sanitized_history,
        "messages": [HumanMessage(content=current_content)]
    }
    conv_config = {
        "callbacks":[callback]
    }
    response = conversation_chain.invoke(message_with_history, config=conv_config)

    # TODO: [Test this codebase] Parse the json response from the AI agent
    parsed_response = json_parser(response)
    agent_response = parsed_response.get(
        "response",
        "I'm not sure that I understood what you said, could please repeat it?"
    )
    # print(f"- AI Agent response: {agent_response}")
    # print(f"- Parsed JSON response: {parsed_response}")
    response_malicious_intelligence = {}
    for key in ['bankAccounts', 'upiIds', 'phishingLinks', 'phoneNumbers']:
        items = parsed_response.get(key, [])
        if isinstance(items, list):
            response_malicious_intelligence[key] = [item.strip() for item in items]
    print(f"- Extracted malicious intelligence from AI response:\n {response_malicious_intelligence}")
    existing_malicious_intelligence = session_metadata.get("extracted_data", {
        "bankAccounts": [],
        "upiIds": [],
        "phishingLinks": [],
        "phoneNumbers": []
    })
    print(f"- Existing malicious intelligence of the context:\n {existing_malicious_intelligence}")
    # Merge dictionaries and remove duplicates
    merged = {}
    # Get all unique keys from both dictionaries
    all_keys = set(response_malicious_intelligence.keys()).union(existing_malicious_intelligence.keys())
    for key in all_keys:
        list1 = response_malicious_intelligence.get(key, [])
        list2 = existing_malicious_intelligence.get(key, [])
        # Combine and remove duplicates while preserving order
        merged[key] = list(dict.fromkeys(list1 + list2))
    print(f"- Final updatedmalicious intelligence:\n {merged}")

    # Return state updates (track only metadata fields we actually persist)
    session_metadata["extracted_data"] = merged
    session_metadata["turn_count"] += 1
    session_metadata["totalMessageExchanged"] = session_metadata["turn_count"] * 2

    # Return a compact result for the API layer
    return {
        "response": agent_response,
        "extracted_data": merged,
        "session_metadata": session_metadata,
    }

# Conditional edge function
def should_continue(session_metadata:dict):
    """Decide if the conversation should be continued or stopped"""
    print("\n🕵️Checking if the conversation should be continued or stopped")

    if not session_metadata.get("conversation_active", True):
        return "end"
    
    extracted = session_metadata.get("extracted_data",{})
    turn_count = session_metadata.get("turn_count",0)

    print("- Turn count",turn_count)

    # check if the url, bank id and phishing url are present
    has_url = bool(extracted.get("phishingLinks"))
    has_bank_id = bool(extracted.get("bankAccounts"))
    has_upiIds = bool(extracted.get("upiIds"))
    has_phoneNumbers = bool(extracted.get("phoneNumbers"))

    if turn_count >= 10:
        print("\n🕵️Maximum turns reached")
        return "end"

    if (has_url and (has_bank_id or has_upiIds or has_phoneNumbers)) and turn_count >= 3:
        print("\n🕵️Sufficient information collected")
        return "end"
    
    # Continue if we don't have enough information yet
    print("\n🕵️Continuing conversation...")
    return "continue"


# *** MongoDB Section - Start ***
class SessionMetaDataManager:
    def __init__(self,mongo_uri:str,db_name:str):
        self.client = MongoClient(mongo_uri)
        self.db = self.client[db_name]
        self.sessions = self.db.session_metadata

        # create index
        self.sessions.create_index("session_id",unique=True)

    def create_session(self, session_id: str, fraud_detection_result: dict):
        """Create new session metadata when fraud is detected"""

        base_data = {
            "bankAccounts": [],
            "upiIds": [],
            "phishingLinks": [],
            "phoneNumbers": [],
            "suspiciousKeywords": []
        }

        session_data = {
            "session_id":session_id,
            "scamDetected":True,
            "extracted_data": fraud_detection_result.get("extracted_data", base_data),
            "turn_count": 0,
            "conversation_active": True,
            "agentNotes": fraud_detection_result.get("agentNotes", "")
        }

        try:
            self.sessions.insert_one(session_data)
            print(f"Session metadata created for {session_id}")
            return session_data 
        except Exception as e:
            print(f"Session {session_id} already exists: {e}")
            return self.get_session(session_id)

    def get_session(self,session_id:str):
        """Get session metadata"""
        session = self.sessions.find_one({"session_id":session_id})
        if session:
            session.pop('_id', None) # remove mongodb _id

        return session 

    def update_session(self,session_id:str,updates:dict):
        """Update session metadata"""
        
        result = self.sessions.update_one(
            {
                "session_id":session_id
            },
            {
                "$set": updates
            }
        )
        
        return result.modified_count > 0 

    def increment_turn(self,session_id:str):
        """Increment turn count"""
        result = self.sessions.update_one(
            {"session_id":session_id},
            {
                "$inc": {"turn_count":1}
            }
        )

        return result.modified_count > 0
    
# initialize session manager
session_metadata_manager = SessionMetaDataManager(
    mongo_uri = MONGO_URI,
    db_name = DATABASE_NAME
)

# # TODO: Issue with conversational extraction, since format changes
# class MongoDBChatMessageHistoryWithTimestamp(MongoDBChatMessageHistory):
#     def add_user_message(self, content: str) -> None:
#         """Override to include timestamp when adding a human message."""
#         message = HumanMessage(content=content)
#         self._append_message_with_timestamp(message)

#     def add_ai_message(self, content: str) -> None:
#         """Override to include timestamp when adding an AI message."""
#         message = AIMessage(content=content)
#         self._append_message_with_timestamp(message)

#     def _append_message_with_timestamp(self, message):
#         """Internal helper to append a message with timestamp."""
#         message_dict = message.dict()
#         message_dict["session_id"] = self.session_id
#         message_dict["created_at"] = datetime.now(timezone.utc)
#         self.collection.insert_one(message_dict)


def get_chat_history(session_id:str):
    """
    Get or create MongoDB chat history for a session.
    """

    chat_history = MongoDBChatMessageHistory(
        connection_string=MONGO_URI,
        database_name=DATABASE_NAME,
        collection_name=COLLECTION_NAME,
        session_id=session_id,
        history_size=10
    )

    return chat_history 
# *** MongoDB Section - Start ***

# 1. Function calling starts from here
def main(user_input:str,session_id:str, user_image:str = None) -> dict:
    print("------------------ Initiating Honeypot Detection & Conversation ------------------")
    """Runs the entire agentic system from detection to conversational flows"""
    if not session_metadata_manager.get_session(session_id):
        # 2. Detect if its a fraud message or not
        print("1. New Session initiating checks for Fraud Detection.")
        # Prepare content for detection
        if user_image:
             if user_image.startswith("data:"):
                 img_data = user_image
             else:
                 img_data = f"data:image/jpeg;base64,{user_image}"
             
             detection_content = [
                {"type": "text", "text": user_input or " "},
                {"type": "image_url", "image_url": {"url": img_data}}
             ]
        else:
             detection_content = user_input or " "

        intent_detector = detect_fraud_message()
        result = intent_detector.invoke(
            {"messages": [HumanMessage(content=detection_content)]}, 
            config={
                "configurable": {
                    "session_id": session_id
                },
                "save": False,
                "callbacks":[callback]
            }
        )
        
        # this is required for testing purpose
        # print("Metadata after fraud detection", callback.usage_metadata)
        intent_result = json_parser(result)
        print("Fraud detection result", intent_result)

        if intent_result.get("intent") != "fraud":
            print("🟢 Not a fraud message - Ending conversation. No action required")
            print("----------------------------- End -----------------------------\n")
            return {
                "session_id": session_id,
                "extracted_data": {}, 
                "scamDetected": False, 
                "agentNotes": intent_result.get("explanation","")
            }
        
        if intent_result and intent_result.get("intent") == "fraud":
            print("🟥 Fraud Detected - Initializing HoneyPot\n")
            print("Suspicious words", intent_result.get("suspicious_words",""))
            fraud_detection_result = {
                "messages": [],
                "scamDetected": True,
                "extracted_data": {
                    "bankAccounts": [],
                    "upiIds": [],
                    "phishingLinks": [],
                    "phoneNumbers": [],
                    "suspiciousKeywords": intent_result.get("suspicious_words","")
                },
                "turn_count": 0,
                "conversation_active":True,
                "agentNotes": intent_result.get("explanation", "")
            }
            # create session metadata
            session_metadata = session_metadata_manager.create_session(
                session_id = session_id,
                fraud_detection_result = fraud_detection_result,
            )
  
    print("1. Existing session detected", session_id)
    # initialize chat history and get the session metadata
    chat_history = get_chat_history(session_id) 
    session_metadata = session_metadata_manager.get_session(session_id)

    # Add the scammer/fraudster message to the chat history
    print(f"- Fraudster incoming message: '{user_input}' (Image present: {bool(user_image)})")
    if user_image:
        if user_image.startswith("data:"):
            img_data = user_image
        else:
            img_data = f"data:image/jpeg;base64,{user_image}"
            
        user_content = [
            {"type": "text", "text": user_input or " "},
            {"type": "image_url", "image_url": {"url": img_data}}
        ]
        chat_history.add_message(HumanMessage(content=user_content))
    else:
        user_content = user_input
        chat_history.add_user_message(user_input)
        
    print("- Chat History fetched", len(chat_history.messages))
    print("2. Generating agentic response based on chat history")
    # Generate agent response
    agent_result = agentic_conversational_agent(chat_history, session_metadata)
    agent_response = agent_result["response"]
    chat_history.add_ai_message(agent_response)
    updated_metadata = agent_result["session_metadata"]

    # update the metadata store with new extractions
    session_metadata_manager.update_session(session_id, updated_metadata)
    
    print(f"- Agent: {agent_response}")
    print(f"- Intelligence so far: {updated_metadata['extracted_data']}")
    # Check if conversation should end
    updated_metadata["conversation_active"] = should_continue(updated_metadata)
    print("- Conversation active", updated_metadata)
    
    if updated_metadata["conversation_active"] != "continue":
        print(f"\n[Session {session_id}] Conversation ended")
        print("=" * 60)
        print("FINAL EXTRACTED INFORMATION")
        print("=" * 60)
        
        final_extracted_elements = {
            "sessionId": session_id,
            "scamDetected": updated_metadata.get("scamDetected", False),
            "totalMessagesExchanged": updated_metadata.get("totalMessageExchanged", 0),
            "extractedIntelligence": updated_metadata["extracted_data"],
            "agentNotes": updated_metadata.get("agentNotes", "")
        }

        print("☎️ Calling GUVI endpoint", json.dumps(final_extracted_elements, indent=2))
        # response = requests.post(
        #     "https://hackathon.guvi.in/api/updateHoneyPotFinalResult",
        #     json=final_extracted_elements,timeout=5
        # )
        # print("API status code",response.status_code)
        
    print("----------------------------- End -----------------------------\n")
    return {"status": True, "reply": agent_response}
