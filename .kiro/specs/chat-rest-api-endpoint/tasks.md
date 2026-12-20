# Implementation Plan

## Chat REST API Endpoint Bugfix

This plan follows the bug condition methodology to fix the chat communication failure when WebSocket is unavailable.

---

- [ ] 1. Write bug condition exploration test
  - **Property 1: Bug Condition** - WebSocket Unavailable Chat Failure
  - **CRITICAL**: This test MUST FAIL on unfixed code - failure confirms the bug exists
  - **DO NOT attempt to fix the test or the code when it fails**
  - **NOTE**: This test encodes the expected behavior - it will validate the fix when it passes after implementation
  - **GOAL**: Surface counterexamples that demonstrate the bug exists
  - **Scoped PBT Approach**: For deterministic bugs, scope the property to the concrete failing case(s) to ensure reproducibility
  - **Test Implementation**:
    - Test that `sendWS()` returns false when `window.ws` is null
    - Test that `sendWS()` returns false when `window.ws.readyState !== 1`
    - Test that chat messages are discarded when WebSocket is unavailable
    - Test that no REST fallback exists in the current implementation
  - **Expected Behavior Properties from Design**:
    - For any chat request where WebSocket is unavailable, REST API should accept the payload and return agent response
    - Session history should be updated with both user message and agent response
  - Run test on UNFIXED code
  - **EXPECTED OUTCOME**: Test FAILS (this is correct - it proves the bug exists)
  - Document counterexamples found to understand root cause:
    - "Chat message 'hello' was discarded with 'Not connected yet — retrying…'"
    - "No backend endpoint exists at POST /api/chat"
    - "No sendRESTChat() function exists in workspace.chat.js"
  - Mark task complete when test is written, run, and failure is documented
  - _Requirements: 2.1, 2.2, 2.3, 2.4_

- [ ] 2. Write preservation property tests (BEFORE implementing fix)
  - **Property 2: Preservation** - WebSocket Communication Unchanged
  - **IMPORTANT**: Follow observation-first methodology
  - **Observe behavior on UNFIXED code for non-buggy inputs**:
    - When `window.ws.readyState === 1`, `sendWS()` returns true
    - WebSocket sends message as JSON with `event: "chat"`
    - Backend receives via `/ws/automl` WebSocket handler
    - `orchestrator.handle_message()` is called with chat event
    - Agent response is streamed back via WebSocket events
    - Session history is persisted via `runlog.save_chat()`
  - **Write property-based tests capturing observed behavior patterns**:
    - For all inputs where WebSocket IS available (readyState === 1), WebSocket remains the primary channel
    - `sendWS()` returns true and message is delivered via WebSocket
    - All event types (chat, start, stop, state, snapshot) continue via WebSocket
    - Real-time status updates (training progress, agent messages) flow via WebSocket
    - Live event streaming (model_training, profiling, dataset_preview) works via WebSocket
  - **Property-based testing generates many test cases for stronger guarantees**
  - Run tests on UNFIXED code
  - **EXPECTED OUTCOME**: Tests PASS (this confirms baseline behavior to preserve)
  - Mark task complete when tests are written, run, and passing on unfixed code
  - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5_

- [ ] 3. Fix for WebSocket unavailable chat failure

  - [ ] 3.1 Add POST /api/chat endpoint in backend/api/automl.py
    - Create new FastAPI route `@app.post("/api/chat")`
    - Accept JSON body: `{"message": str, "project_id": str | None, "session_id": str | None}`
    - Validate project_id against database (reuse existing validation helpers)
    - Validate session_id if provided
    - Call `orchestrator.handle_message({"event": "chat", "message": message, "project_id": project_id, "session_id": session_id})`
    - Use `asyncio.to_thread()` for synchronous `handle_message()` call (match WebSocket handler pattern)
    - Query session history after `handle_message()` completes to get last agent message
    - Return JSON response with agent's reply: `{"text": str, "agent": str}`
    - Handle errors gracefully with appropriate HTTP status codes
    - _Bug_Condition: isBugCondition(input) where window.ws = null OR window.ws.readyState != 1_
    - _Expected_Behavior: REST API accepts chat payload, invokes handle_message(), returns agent response_
    - _Preservation: WebSocket communication remains primary when available_
    - _Requirements: 2.1, 2.2, 2.3, 2.4_

  - [ ] 3.2 Add REST fallback function in workspace.chat.js
    - Create `sendRESTChat(message, projectId, sessionId)` function
    - POST to `/api/chat` with JSON body: `{"message": message, "project_id": projectId, "session_id": sessionId}`
    - Handle successful response: call `addMsg("agent", response.text, response.agent)`
    - Handle HTTP errors: show toast notification with error message
    - Handle network errors: show toast notification with connection error
    - Return true on success, false on failure
    - _Bug_Condition: isBugCondition(input) where WebSocket is unavailable_
    - _Expected_Behavior: Frontend falls back to REST when WebSocket fails, displays agent response_
    - _Preservation: REST fallback only used when WebSocket unavailable_
    - _Requirements: 2.1, 2.2_

  - [ ] 3.3 Modify chatSend() to use REST fallback
    - Locate `chatSend()` function in workspace.chat.js
    - Current behavior: call `sendWS()`, if false, show "Not connected yet — retrying…"
    - New behavior: call `sendWS()`, if false, call `sendRESTChat()` instead
    - Track fallback state (optional): inform user of degraded mode
    - Ensure user message is displayed immediately regardless of transport
    - _Bug_Condition: isBugCondition(input) where sendWS() returns false_
    - _Expected_Behavior: Chat messages delivered via REST when WebSocket unavailable_
    - _Preservation: WebSocket tried first, REST only as fallback_
    - _Requirements: 2.1, 2.2_

  - [ ] 3.4 Verify bug condition exploration test now passes
    - **Property 1: Expected Behavior** - REST Chat Fallback Works
    - **IMPORTANT**: Re-run the SAME test from task 1 - do NOT write a new test
    - The test from task 1 encodes the expected behavior
    - When this test passes, it confirms the expected behavior is satisfied
    - Run bug condition exploration test from step 1
    - **EXPECTED OUTCOME**: Test PASSES (confirms bug is fixed)
    - Verify:
      - `sendWS()` returns false when WebSocket unavailable
      - `sendRESTChat()` function exists and works
      - POST /api/chat endpoint responds correctly
      - Chat messages are delivered when WebSocket is down
    - _Requirements: 2.1, 2.2, 2.3, 2.4_

  - [ ] 3.5 Verify preservation tests still pass
    - **Property 2: Preservation** - WebSocket Communication Unchanged
    - **IMPORTANT**: Re-run the SAME tests from task 2 - do NOT write new tests
    - Run preservation property tests from step 2
    - **EXPECTED OUTCOME**: Tests PASS (confirms no regressions)
    - Verify:
      - WebSocket remains primary when available (readyState === 1)
      - `sendWS()` returns true when WebSocket connected
      - REST fallback is NOT invoked when WebSocket is healthy
      - All event types still flow via WebSocket
      - Real-time updates still work
    - Confirm all tests still pass after fix (no regressions)

- [ ] 4. Checkpoint - Ensure all tests pass
  - Run all unit tests: `pytest backend/tests/`
  - Run all integration tests for chat communication
  - Verify WebSocket path works: start server, connect via WebSocket, send chat message
  - Verify REST fallback works: disable WebSocket, send chat message via REST
  - Verify session history persistence for both paths
  - Ask the user if questions arise
  - _Requirements: All requirements validated_

---

## Summary

This implementation plan follows the bug condition methodology:

1. **Explore** (Task 1): Write property-based tests confirming the bug exists (WebSocket failure causes chat to fail with no fallback)

2. **Preserve** (Task 2): Write property-based tests capturing WebSocket behavior when it works, ensuring we don't break it

3. **Implement** (Task 3): Add REST endpoint and frontend fallback, then verify both test suites pass

4. **Validate** (Task 4): Comprehensive checkpoint ensuring all tests pass
