# HoneyPot Agent API

## Description
The system is designed to extract the intelligence from the spam messages. The agent detects the scam, on proper scam detection a conversational agent takes over the conversation with the fraudster. The agent actively involves in multi-turn conversation and simultaneously fetches the required intelligence like phishing link, contact number, bank account number and UPI ID.

## Tech Stack
- Python 3.12
- FastAPI
- LangChain
- AWS Bedrock
- MongoDB

# Project setup
- Create a virtual environment.
- Install the dependencies from requirements.txt file.
- Set environment variables
- Run the application
```
uvicorn src.main:app --reload
```

## API Endpoint
- URL: https://dev.ai.showdigital.in/honeypot/v1/chat
- Method: POST
- Authentication: x-api-key header

## Approach
```
- The system detects scam messages and automatically responds to fraudsters. It collects important details like bank/UPI information and phishing links in real time.

- When a scam is detected, the conversation is handed over to a special AI agent. The agent acts like a real, trusting person to keep the scammer engaged.

- While talking, the AI carefully asks questions to gather more useful information and better understand the scammer’s methods.

```