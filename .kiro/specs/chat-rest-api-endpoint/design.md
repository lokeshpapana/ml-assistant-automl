# Chat REST API Endpoint Bugfix Design

## Overview

This bugfix adds a REST API endpoint for chat communication with the intelligent interviewer as a fallback when WebSocket connections fail. The current system only supports WebSocket-based chat (`/ws/automl`), which causes complete communication failure in network environments where WebSocket connections are unstable or blocked. The fix introduces `POST /api/chat` to provide an HTTP-based alternative while preserving WebSocket as the primary real-time channel.

## Glossary

- **Bug_Condition (C)**: The condition when a user attempts to send a chat message but WebSocket is unavailable (readyState !== 1), resulting in the message failing with "Not connected yet — retrying…" and no LLM communication
- **Property (P)**: The desired behavior - chat messages should be delivered to the intelligent interviewer and responses returned via REST API when WebSocket is unavailable
- **Preservation**: All existing WebSocket-based communication must continue to work identically when available; REST is a fallback only
- **handle_message**: The method in `backend/orchestrator.py` that processes chat events via `orchestrator.handle_message({"event": "chat", "message": text, ...})`
- **chat()**: The method in `backend/agents/intelligent_interviewer.py` that processes user messages and returns LLM responses
- **sendWS()**: The frontend function in `backend/static/workspace.chat.js` that attempts WebSocket communication and currently returns false when unavailable

## Bug Details

### Bug Condition

The bug manifests when a user sends a chat message through the website UI and the WebSocket connection is unavailable or has failed. The `sendWS()` function in `workspace.chat.js` checks `window.ws.readyState === 1` and returns false when the condition is not met, causing the message to be discarded with only a "Not connected yet — retrying…" system message displayed.

**Formal Specification:**
```
FUNCTION isBugCondition(input)
  INPUT: input of type ChatRequest {message, project_id, session_id}
  OUTPUT: boolean

  RETURN input.userAttemptsToSendMessage = true
         AND (window.ws = null
              OR window.ws.readyState != 1
              OR webSocketConnectionHasFailed = true)
         AND NOT restApiFallbackExists()
         AND NOT chatMessageDelivered()
END FUNCTION
```

### Examples

- **WebSocket Connection Failed**: User opens the application behind a corporate firewall that blocks WebSocket connections. The user types "I want to predict customer churn" and clicks send. The message fails with "Not connected yet — retrying…" and the LLM never receives it.

- **Network Intermittence**: User is on an unstable mobile connection. WebSocket disconnects during a conversation. The user sends "use accuracy metric" but the message is lost because `sendWS()` returns false.

- **Server Restart**: During a server restart, the WebSocket connection drops. User attempts to continue the conversation with "start the run" but receives only the retry message with no actual communication.

- **Expected Behavior (After Fix)**: User sends message when WebSocket is unavailable. The frontend automatically falls back to REST API `POST /api/chat`. The intelligent interviewer processes the message via the same `handle_message()` path. The response is displayed in the chat thread, and the session history is persisted correctly.

## Expected Behavior

### Preservation Requirements

**Unchanged Behaviors:**
- WebSocket communication must continue to be the primary real-time channel when available
- All chat messages sent via WebSocket must be processed through `handle_message()` exactly as before
- Chat persistence to session history via `runlog.save_chat()` must work identically for both WebSocket and REST paths
- The intelligent interviewer's `chat()` method behavior must remain unchanged regardless of transport
- Frontend message rendering (`addMsg()`, `richText()`) must display responses identically for both transports

**Scope:**
All inputs where WebSocket IS available (readyState === 1) should be completely unaffected by this fix. This includes:
- Real-time status updates (training progress, agent messages)
- Live event streaming (model_training, profiling, dataset_preview events)
- Bidirectional communication for start/stop commands
- All existing WebSocket event types (chat, start, stop, state, snapshot)

## Hypothesized Root Cause

Based on the bug analysis, the issues are:

1. **No Fallback Mechanism**: The `sendWS()` function in `workspace.chat.js` simply returns false when WebSocket is unavailable, with no alternative communication path
   - Line 419-420: `if (window.ws && window.ws.readyState === 1) { window.ws.send(JSON.stringify(obj)); return true; } return false;`
   - The `chatSend()` function displays a retry message but makes no further attempt

2. **Missing REST Endpoint**: The backend has no REST endpoint for chat communication
   - `backend/api/automl.py` has endpoints for start, stop, state, but not chat
   - The `handle_message()` method supports `event: "chat"` but is only called from WebSocket handler

3. **Synchronous vs Async Bridge**: The orchestrator's `handle_message()` is synchronous but WebSocket handler uses `asyncio.to_thread()` to bridge - REST endpoint would need similar handling

4. **Event Bus Dependency**: The `_agent_reply()` method publishes responses via `self._emit()` which goes through the event bus, designed for WebSocket streaming - REST needs a way to return the response directly

## Correctness Properties

Property 1: Bug Condition - REST Chat Fallback Works

_For any_ chat request where the WebSocket is unavailable (readyState !== 1) and the frontend falls back to REST API `POST /api/chat`, the fixed system SHALL accept the JSON payload `{message, project_id, session_id}`, invoke `handle_message()` with the chat event, persist the chat to session history, and return the agent's response in the HTTP response body.

**Validates: Requirements 2.1, 2.2, 2.3, 2.4**

Property 2: Preservation - WebSocket Communication Unchanged

_For any_ chat request where WebSocket IS available (readyState === 1), the fixed system SHALL continue to use WebSocket as the primary communication channel, processing messages through `sendWS()` exactly as before, with no change to message delivery, event streaming, or response rendering.

**Validates: Requirements 3.1, 3.2, 3.3, 3.4, 3.5**

## Fix Implementation

### Changes Required

**File**: `backend/api/automl.py`

**Function**: New endpoint `chat_with_interviewer`

**Specific Changes**:
1. **Add REST Chat Endpoint**: Create `POST /api/chat` endpoint
   - Accept JSON body: `{"message": str, "project_id": str | None, "session_id": str | None}`
   - Validate project_id/session_id against database (reuse existing validation helpers)
   - Call `orchestrator.handle_message({"event": "chat", "message": message, "project_id": project_id, "session_id": session_id})`
   - Return response with agent's reply

2. **Synchronous Execution Bridge**: Use `asyncio.to_thread()` for `handle_message()` call
   - Match WebSocket handler pattern (line 364: `result = await asyncio.to_thread(orch.handle_message, message)`)
   - Ensure thread-safety with orchestrator's internal lock

3. **Response Capture**: Modify response mechanism for REST context
   - Option A: Add a synchronous response capture mode to orchestrator
   - Option B: Query session history after `handle_message()` completes to get last agent message
   - Recommended: Option B - simpler, reuses existing persistence

**File**: `backend/static/workspace.chat.js`

**Function**: `chatSend()`, `sendWS()` (modified)

**Specific Changes**:
1. **Add REST Fallback Function**: Create `sendRESTChat()` function
   - POST to `/api/chat` with JSON body
   - Handle response and display agent reply via `addMsg("agent", response.text, response.agent)`
   - Handle errors gracefully with toast notification

2. **Modify chatSend()**: Add fallback logic
   - Try `sendWS()` first
   - If returns false, call `sendRESTChat()` instead of just showing "Not connected" message
   - Track fallback state to inform user of degraded mode

3. **Add Connection Status Indicator**: Optional UX improvement
   - Show indicator when operating in REST fallback mode
   - Inform user that real-time updates are unavailable

**File**: `backend/orchestrator.py`

**Function**: `handle_message()` (no changes needed)

**Specific Changes**:
1. **No Changes Required**: The existing `handle_message()` already supports chat events
   - It calls `self.interviewer.chat(text)` for intelligent mode
   - It persists via `runlog.save_chat()`
   - It emits responses via `_agent_reply()`

2. **Response Capture for REST**: For REST endpoint to receive response
   - The `_agent_reply()` emits to event bus for WebSocket clients
   - REST endpoint will need to either:
     a) Capture the response before it's emitted, or
     b) Read the last agent message from session history after `handle_message()` returns

## Testing Strategy

### Validation Approach

The testing strategy follows a two-phase approach: first, verify the bug exists by demonstrating WebSocket failure scenarios, then verify the REST fallback works correctly and preserves all existing behavior.

### Exploratory Bug Condition Checking

**Goal**: Confirm the bug condition by simulating WebSocket unavailability and verifying chat fails without REST fallback.

**Test Plan**: Write tests that simulate the WebSocket unavailable state and attempt to send chat messages. Verify the messages fail on the current unfixed code.

**Test Cases**:
1. **WebSocket Null Test**: Set `window.ws = null`, attempt `chatSend("hello")`, verify failure (will fail on unfixed code)
2. **WebSocket Closed Test**: Set `window.ws.readyState = 0` (CONNECTING), attempt chat, verify failure
3. **Network Failure Test**: Simulate network disconnection during WebSocket communication, verify chat fails

**Expected Counterexamples**:
- Chat messages are discarded with "Not connected yet — retrying…" message
- No message is sent to backend, no LLM response is generated
- Session history is not updated

### Fix Checking

**Goal**: Verify that for all inputs where the bug condition holds (WebSocket unavailable), the fixed function produces the expected behavior (REST fallback works).

**Pseudocode:**
```
FOR ALL input WHERE isBugCondition(input) DO
  result := sendRESTChat(input)
  ASSERT result.status = 200
  ASSERT result.text IS NOT EMPTY
  ASSERT session_history_contains(input.message)
  ASSERT session_history_contains(result.text)
END FOR
```

### Preservation Checking

**Goal**: Verify that for all inputs where the bug condition does NOT hold (WebSocket available), the fixed function produces the same result as the original function.

**Pseudocode:**
```
FOR ALL input WHERE NOT isBugCondition(input) DO
  ASSERT sendWS(input) = true
  ASSERT restFallbackWasNotInvoked()
  ASSERT webSocketReceivedMessage(input)
END FOR
```

**Testing Approach**: Property-based testing is recommended for preservation checking because:
- It generates many test cases automatically across different chat scenarios
- It catches edge cases where REST might interfere with WebSocket operation
- It provides strong guarantees that WebSocket remains primary

**Test Plan**: Test WebSocket-first behavior with various message types and verify REST is never invoked when WebSocket is healthy.

**Test Cases**:
1. **WebSocket Priority Test**: With WebSocket connected, send chat, verify `sendWS()` returns true, verify `sendRESTChat()` is never called
2. **Event Streaming Preservation**: Verify training events, status updates still flow via WebSocket after REST endpoint is added
3. **Session History Consistency**: Send messages via both WebSocket and REST (in different test scenarios), verify both persist correctly to the same session

### Unit Tests

- Test REST endpoint with valid chat message payload
- Test REST endpoint with missing/invalid project_id
- Test REST endpoint with missing session_id
- Test REST endpoint handles orchestrator errors gracefully
- Test `sendRESTChat()` function handles HTTP errors
- Test `chatSend()` correctly chooses WebSocket vs REST

### Property-Based Tests

- Generate random chat messages and verify REST endpoint processes them correctly
- Generate random orchestrator states (IDLE, TRAINING, etc.) and verify chat works in all states
- Test that session history is consistently updated regardless of transport method
- Test that intelligent interviewer state is preserved across REST calls

### Integration Tests

- Test full chat conversation via REST: send message, receive response, verify persistence
- Test WebSocket to REST fallback transition: start with WebSocket, simulate disconnect, verify REST takes over
- Test REST to WebSocket transition: send message via REST, then WebSocket reconnects, verify subsequent messages use WebSocket
- Test concurrent sessions: multiple projects using REST and WebSocket simultaneously
- Test chat message triggers interview completion and "start" command works via REST
