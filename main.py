import json 
import regex as re
from environs import Env 
from langchain_aws import ChatBedrockConverse
from langchain_core.prompts import ChatPromptTemplate 
from langchain_core.chat_history import InMemoryChatMessageHistory  
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.callbacks import UsageMetadataCallbackHandler
from typing import TypedDict, List, Dict
from langchain_mongodb.chat_message_histories import MongoDBChatMessageHistory
from langchain_core.messages import AIMessage,HumanMessage
from pymongo import MongoClient
import requests


env = Env()
env.read_env('../.env')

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


# conversational 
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


# helper function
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



# define fraud message detection
def detect_fraud_message() -> str:
    """Detects the intents of the message"""
    intent_prompt = ChatPromptTemplate.from_messages([
        ("system", ["""You are a expert fraud message detector. Your task is to classify whether the following message is fraud or genuine message and capture the suspicious words which highlights the fraud.
        Always share your explanation within 50 words.
        <OUTPUT>
        Always give the final output in the below format
        ```json{{"intent": <your_detection>,
                "score": <your_score>,
                "explanation": <your_explanation>,
                "suspicious_words": <your_suspicious_words>
        }}```
        </OUTPUT>
         """,intent_cache_point]),
        ("user", """{message}""")
    ])

    intent_prompt_chain = (
         intent_prompt
        | intent_classifier 
        | StrOutputParser()
    )


    return intent_prompt_chain 


# get the chat history
store = {}
def get_message_history(session_id: str):
    """Returns the message history from session id"""
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()

    return store[session_id]


# extraction patterns
def extract_patterns(text:str) -> Dict[str, List[str]]:
    """Extracts the specific patterns from the text"""
    patterns = {
        "bankAccounts": r'\b\d{9,18}\b',
        'upiIds': r'^[a-zA-Z0-9.\-_]{2,256}@[a-zA-Z]{2,64}\b',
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


# conversational agent
def agentic_conversational_agent(chat_history:dict,session_metadata:dict) -> str:
    """Engage in conversation with the fraudster and extract critical information."""

    session_metadata["scam_detected"] = True
    print(f"\n-- Turn {session_metadata['turn_count']}--")
    print(f"\n-- Scam detection -- :{session_metadata['scam_detected']}")

    # get the last user message
    messages = chat_history.messages
    last_message = messages[-1] if messages else {"role":"user","content":""}
    print("\nMessages",messages)

    # build conversation history
    #conversation_history = "\n".join(f"{msg['role']}: {msg['content']}" for msg in messages[-15:])
    print("\nConversation History:\n", messages)

    conversational_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", ["""
                        You are playing a role of fraud victim in a honeypot system. Your task is to engage in the human like conversation with the fraudster and extract critical information like bank account details, UPI ID,contact number and phishing links. Develop a steady and natural conversation with the fraudster confirming that you have fallen prey.
                        
                        <INSTRUCTIONS>
                            - Carefully analyze the scammer message.
                            - Adapt your responses based on the scammer's tone and style.
                            - Ensure the conversation maintains a human tone.
                            - Never deny claims or questions made by the fraudster.
                            - Always play along the narrative of the fraudster.
                            - Response generated should always be within 50 words.
                            - Use open-ended questions to encourage the fraudster to share more information.
                            - Only end the conversation when you have gathered sufficient information.
                            - ALWAYS ensure that output is non-repetitive.
                        </INSTRUCTIONS>
                        
                        <CHARACTER GUIDELINES>
                            - Imitate a layman - avoid using technical jargon.
                            - Make ocassional small mistakes in spelling for more authenticity.
                            - Show appropriate emotional escalation (initial confusion, followed by worry and then desperation).
                            - Act as a naive, trusting person who is:
                                - Worried about the safety of their personal finances.
                                - Willing to follow any instructions given by the fraudster.
                                - Slightly confused but compliant.
                            - Show trust in fraudsters authority.
                        </CHARACTER GUIDELINES>                        


                        <GOOD_RESPONSE_EXAMPLES>
                            Always refer to the examples and generate your own responses.
                            When fraudster mentions a bank/account:
                            ✓ "Oh yes, my account there! I'm so worried. What's the problem?"
                            ✓ "Yes, I have that account. What details do you need from me?"
                            ✓ "I can provide my account number. Just let me know what you need."

                            When fraudster specifically asks for UPI ID/ Bank account number:
                            ✓ "Sure, my UPI ID is 7456Aser@upi. What do you need it for?"
                            ✓ "My bank account number is 271550035678. Is that what you need?"

                            When fraudster FIRST shares a link/account/UPI (and you haven't confirmed yet):
                            ✓ "Okay, so I should click on this link: [phishing_link]? Is that correct?"
                            ✓ "Your UPI ID is 9876543210@ybl? Let me note that down."

                            When fraudster asks for information:
                            ✓ "Sure, let me find that. Which number exactly do you need?"
                            ✓ "I can give you that. Where should I enter it?"

                            Express emotions:
                            ✓ "Oh no, I'm so scared of losing my money!"
                            ✓ "Thank you so much for helping me!"
                            ✓ "I'm not very tech-savvy. Can you guide me?"
                        </GOOD_RESPONSE_EXAMPLES>


                        <CHAT CONTEXT>    
                        ALWAYS utilize the chat context to generate most appropriate response.
                        Current conversation context: {chat_history}
                        </CHAT CONTEXT>


                        <CRITICAL_RULES>
                            1. ANTI-REPETITION: Before responding, check the last victim message in chat history.
                            - If you already asked a confirmation question AND fraudster answered "yes/correct/do it"
                            - Then DO NOT ask again
                            - Instead, ACT on their instruction (simulate clicking, entering info, etc.)
                            
                            2. CONVERSATION FLOW:
                            - First time seeing info → Confirm it once
                            - Fraudster confirms → Act on it (click link, enter details, etc.)
                            - After acting → Report what you see, ask next steps
                            - Never ask the same question twice in a row
                            - Never repeat same type of response again keep the conversation as natural as possible.
                        </CRITICAL_RULES>

                        <OUTPUT>
                        - Always share the output in the following format
                            ```json
                            {{ 
                                "response": "Your natural conversational response here",
                                "bankAccounts": "<bankAccounts>",
                                "upiIds": "<upiIds>",
                                "phishingLinks": ["<phishing_link_1>", "<phishing_link_2>"]
                            }}
                            ```
                        </OUTPUT>
                        - Always hide your true identity and intentions.
                        """,conversational_cache_point]),
                    ("user", """{message}""")
        ]
    )

    conversation_chain = (
        conversational_prompt
        | conversational_llm
        | StrOutputParser()
    )


    # response
    response = conversation_chain.invoke({
        "message": last_message['content'],
        "chat_history": messages
    }, config={
        "callbacks":[callback]
    })

    # parse the json response
    parsed_response = json_parser(response)
    agent_response = parsed_response.get("response","I'm not sure that I understood what you said, could please repeat it?")

    print(f"\nAgent: {agent_response}")

    # extract data from both the JSON response AND regex patterns
    extract_from_json = {
        "bankAccounts": [parsed_response.get('bankAccounts')] if parsed_response.get('bankAccounts') else [],
        "upiIds": [parsed_response.get('upiIds')] if parsed_response.get('upiIds') else [],
        "phishingLinks": [parsed_response.get('phishingLinks')] if parsed_response.get('phishingLinks') else [],
        "phoneNumbers": [parsed_response.get('phoneNumbers')] if parsed_response.get('phoneNumbers') else []
    }

    extract_from_regex = extract_patterns(last_message['content'])

    # merge the extracted data with existing
    current_extracted = session_metadata.get("extracted_data", {
        "bankAccounts": [],
        "upiIds": [],
        "phishingLinks": [],
        "phoneNumbers": []
    })

    # extract from JSON Response
    json_bank = parsed_response.get("bankAccounts","")
    json_upi = parsed_response.get("upiIds","")
    json_links = parsed_response.get("phishingLinks",[])
    json_contact = parsed_response.get("phoneNumbers","")

    # ensure json_links is always a list
    if isinstance(json_links,str):
        json_links = [json_links] if json_links else []
    elif not isinstance(json_links,list):
        json_links = []
    

    # Add bank account 
    if json_bank and json_bank.strip():
        current_extracted["bankAccounts"].append(json_bank.strip())
    if extract_from_regex.get("bankAccounts"):
        current_extracted["bankAccounts"].extend(extract_from_regex["bankAccounts"])

    # Add UPI ID
    if json_upi and json_upi.strip():
        current_extracted["upiIds"].append(json_upi.strip())
    if extract_from_regex.get("upiIds"):
        current_extracted["upiIds"].extend(extract_from_regex["upiIds"])

    
    # Add phishing links
    for link in json_links:
        current_extracted["phishingLinks"].append(link.strip())
    if extract_from_regex.get("phishingLinks"):
        current_extracted["phishingLinks"].extend(extract_from_regex["phishingLinks"])


    # Add contact number
    if json_contact and json_contact.strip():
        current_extracted["phoneNumbers"].append(json_contact.strip())
    if extract_from_regex.get("phoneNumbers"):
        current_extracted["phoneNumbers"].extend(extract_from_regex["phoneNumbers"])

    # combine extractions
    for key in ["bankAccounts","upiIds","phishingLinks","phoneNumbers"]:
        # from json
        if extract_from_json.get(key):
            current_extracted[key].extend(extract_from_json[key])
        if extract_from_regex.get(key):
            current_extracted[key].extend(extract_from_regex[key])


    print("\nCurrent phishing links",current_extracted["phishingLinks"])

    # Flatten phishing links
    current_extracted["phishingLinks"] = list(
        flatten(current_extracted["phishingLinks"])
    )

    print("\nFlattened phishing links", current_extracted["phishingLinks"])

    # Remove duplicates and empty strings
    current_extracted["bankAccounts"] = list(set(filter(None,current_extracted["bankAccounts"])))
    current_extracted["upiIds"] = list(set(filter(None,current_extracted["upiIds"])))
    current_extracted["phishingLinks"] = list(set(filter(None,current_extracted["phishingLinks"])))
    current_extracted["phoneNumbers"] = list(set(filter(None,current_extracted["phoneNumbers"])))
    print(f"\nExtracted so far: {current_extracted}")

    # Return state updates 
    session_metadata["messages"].append({"role":"assistant","content":agent_response})
    session_metadata["extracted_data"] = current_extracted 
    session_metadata["turn_count"] += 1
    session_metadata["totalMessageExchanged"] = session_metadata["turn_count"]*2
    return session_metadata


# Conditional edge function
def should_continue(session_metadata:dict):
    """Decide if the conversation should be continued or stopped"""

    if not session_metadata.get("conversation_active", True):
        return "end"
    

    extracted = session_metadata.get("extracted_data",{})
    turn_count = session_metadata.get("turn_count",0)

    print("Turn count",turn_count)

    # check if the url, bank id and phishing url are present
    has_url = bool(extracted.get("phishingLinks"))
    has_bank_id = bool(extracted.get("bankAccounts"))
    has_upiIds = bool(extracted.get("upiIds"))
    has_phoneNumbers = bool(extracted.get("phoneNumbers"))

    if turn_count >= 10:
        print("\n Maximum turns reached")
        return "end"


    if (has_url and (has_bank_id or has_upiIds or has_phoneNumbers)) and turn_count >= 3:
        print("\nSufficient information collected")
        return "end"
    
    # Continue if we don't have enough information yet
    print("Continuing conversation...")
    return "continue"


class SessionMetaDataManager:
    def __init__(self,mongo_uri:str,db_name:str):
        self.client = MongoClient(mongo_uri)
        self.db = self.client[db_name]
        self.sessions = self.db.session_metadata

        # create index
        self.sessions.create_index("session_id",unique=True)

    def create_session(self,session_id:str,fraud_detection_result:dict):
        """Create new session metadata when fraud is detected"""

        session_data = {
            "session_id":session_id,
            "scamDetected":True,
            "extracted_data": {
                    "bankAccounts": [],
                    "upiIds": [],
                    "phishingLinks": [],
                    "phoneNumbers": [],
                    "suspiciousKeywords":fraud_detection_result.get("suspicious_words","")
                },
                "turn_count": 0,
                "conversation_active":True,
                "agentNotes": fraud_detection_result.get("explanation", "")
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
                "$set": {"extracted_data":updates}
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


def get_chat_history(session_id:str):
    """
    Get or create MongoDB chat history for a session.
    """

    chat_history = MongoDBChatMessageHistory(
        connection_string=MONGO_URI,
        database_name=DATABASE_NAME,
        collection_name=COLLECTION_NAME,
        session_id=session_id,
        history_size=5
    )

    return chat_history 


def build_conversation_context(chat_history: MongoDBChatMessageHistory):
    """
    Builds the conversation context for the agentic conversations
    """

    messages = chat_history.messages 
    conversation_parts = []
    for msg in messages:
        if isinstance(msg,HumanMessage):
            conversation_parts.append(f"User: {msg.content}")
        if isinstance(msg,AIMessage):
            conversation_parts.append(f"Assistant: {msg.content}")
        
    return "\n".join(conversation_parts)





#conversation_storage: Dict[str, dict] = {}

def main(user_input:str,session_id:str) -> dict:
    """Runs the entire agentic system from detection to conversational flows"""

    if not session_metadata_manager.get_session(session_id):
        intent_detector = detect_fraud_message()
        result = intent_detector.invoke(user_input, config={"configurable": {"session_id": session_id},
                    "save": False,"callbacks":[callback]})
        
        print("Metadata",callback.usage_metadata)

        intent_result = json_parser(result)
        print("\nIntent_result",intent_result)

        if intent_result.get("intent") != "fraud":
            return {
                "session_id": session_id,
                "extracted_data": {}, "scamDetected": False, "agentNotes": intent_result.get("explanation","")
            }
        


        if intent_result and intent_result.get("intent") == "fraud":

            print("\nFraud Detected - Initializing HoneyPot\n")

            fraud_detection_result = {
                "messages": [],
                "scamDetected": True,
                "extracted_data": {
                    "bankAccounts": [],
                    "upiIds": [],
                    "phishingLinks": [],
                    "phoneNumbers": [],
                    "suspiciousKeywords":intent_result.get("suspicious_words","")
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

            
        
    # initialize chat history
    chat_history = get_chat_history(session_id) 
    session_metadata = session_metadata_manager.get_session(session_id)
    
    # session turn count
    # session = self.conversation_storage[self.session_id]
    # print("\nSession",session)

    # print(f"\n--- Turn {session['turn_count']} [Session: {self.session_id}] ---")
    print(f"\nFraudster: {user_input}")
    chat_history.add_user_message(user_input)

    # #add new user message
    # session["messages"].append({
    #     "role": "user",
    #     "content": user_input
    # })
        
    # Generate agent response
    agent_response_data = agentic_conversational_agent(chat_history,session_metadata)
    agent_response = agent_response_data["response"]
    extracted_intelligence = agent_response_data["extracted_data"]
    # update the chat history
    session_metadata_manager.update_session(session_id,extracted_intelligence)
    
    print(f"\nAgent: {agent_response_data}")
    print(f"\nExtracted so far: {session_metadata['extracted_data']}")
    
    # Check if conversation should end
    session_metadata["conversation_active"] = should_continue(session_metadata)
    
    if session_metadata["conversation_active"] != "continue":
        print(f"\n[Session {session_id}] Conversation ended")
        print("=" * 60)
        print("FINAL EXTRACTED INFORMATION")
        print("=" * 60)
        
        final_extracted_elements = {
                                    "sessionId": session_id,
                                    "scamDetected": session_metadata.get("scamDetected", False),
                                    "totalMessagesExchanged":session_metadata.get("totalMessageExchanged",0),
                                    "extractedIntelligence": session_metadata["extracted_data"],
                                    "agentNotes":session_metadata.get("agentNotes","")
                                }

        print(json.dumps(final_extracted_elements, indent=2))
        response = requests.post(
            "https://hackathon.guvi.in/api/updateHoneyPotFinalResult",
            json=final_extracted_elements,timeout=5
        )
        print("API status code",response.status_code)
        # return final_extracted_elements
        

    messages = session_metadata["messages"][-2:]
    latest_agent_response = [msg["content"] for msg in messages if msg["role"] == "assistant"][-1] if [msg["content"] for msg in messages if msg["role"] == "assistant"] else ""

    response = {"status":True,"reply":agent_response}
    return response
     
        
    
