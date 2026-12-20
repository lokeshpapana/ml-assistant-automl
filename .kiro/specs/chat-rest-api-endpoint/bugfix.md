# Bugfix Requirements Document

## Introduction

Users cannot communicate with the intelligent interviewer through the website when WebSocket connections fail. The current system only exposes the LLM chat functionality through a WebSocket endpoint (`/ws/automl`), which has connectivity issues in certain network environments. This bugfix adds REST API endpoints as an alternative communication channel, ensuring the LLM (Llama 3.2 3B via Ollama) remains accessible via standard HTTP POST requests.

## Bug Analysis

### Current Behavior (Defect)

1.1 WHEN a user sends a chat message through the website THEN the system only attempts WebSocket communication via `/ws/automl` with no fallback

1.2 WHEN the WebSocket connection fails or is unavailable THEN the system displays "Not connected yet — retrying…" and the user cannot communicate with the LLM

1.3 WHEN a user sends a chat message with event type "chat" over WebSocket THEN the system processes it through `orchestrator.handle_message()` which calls `intelligent_interviewer.chat()` but this is not accessible via REST

1.4 WHEN the frontend JavaScript `sendWS()` function detects WebSocket is not ready (readyState !== 1) THEN the system returns false and the chat message fails silently

### Expected Behavior (Correct)

2.1 WHEN a user sends a chat message through the website THEN the system SHALL provide a REST API endpoint `POST /api/chat` as an alternative to WebSocket

2.2 WHEN the WebSocket connection fails or is unavailable THEN the system SHALL gracefully fall back to REST API communication and display the LLM response

2.3 WHEN a user sends a chat message via `POST /api/chat` with `{"message": "...", "project_id": "...", "session_id": "..."}` THEN the system SHALL invoke `intelligent_interviewer.chat()` and return the LLM response

2.4 WHEN the REST chat endpoint is called THEN the system SHALL persist the chat message to the session history (same as WebSocket path)

2.5 WHEN the frontend sends a chat message THEN the system SHALL attempt WebSocket first, then fall back to REST API if WebSocket is unavailable

### Unchanged Behavior (Regression Prevention)

3.1 WHEN WebSocket is available and working THEN the system SHALL CONTINUE TO use WebSocket for real-time chat communication

3.2 WHEN a chat message is sent via WebSocket THEN the system SHALL CONTINUE TO process it through `handle_message()` and emit responses via the event bus

3.3 WHEN a chat message is sent THEN the system SHALL CONTINUE TO persist messages to the session history regardless of transport (WebSocket or REST)

3.4 WHEN the intelligent interviewer processes a message THEN the system SHALL CONTINUE TO use the same `chat()` method and conversation state management

3.5 WHEN the frontend displays chat responses THEN the system SHALL CONTINUE TO render them identically regardless of transport method
