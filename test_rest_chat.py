"""Test REST chat endpoint to verify LLM communication works."""

import requests
import json

BASE_URL = "http://localhost:8000"

def test_rest_chat_endpoint():
    """Test that the REST chat endpoint works."""
    print("\n" + "="*80)
    print("Testing REST Chat Endpoint")
    print("="*80)

    # Test 1: Health check
    print("\n1. Health check...")
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"✓ Server healthy: {response.json()}")
    except Exception as e:
        print(f"✗ Server not responding: {e}")
        return False

    # Test 2: Send a chat message via REST
    print("\n2. Sending chat message via REST API...")
    payload = {
        "message": "Hello! I want to predict customer churn.",
        "project_id": None,
        "session_id": None
    }

    try:
        response = requests.post(
            f"{BASE_URL}/api/chat",
            json=payload,
            headers={"Content-Type": "application/json"}
        )

        print(f"Status code: {response.status_code}")

        if response.status_code == 200:
            data = response.json()
            print(f"✓ Response received:")
            print(f"  Agent: {data.get('agent', 'unknown')}")
            print(f"  Text: {data.get('text', 'no text')[:200]}...")
            return True
        else:
            print(f"✗ Request failed: {response.text}")
            return False

    except Exception as e:
        print(f"✗ Error: {e}")
        return False

if __name__ == "__main__":
    success = test_rest_chat_endpoint()

    print("\n" + "="*80)
    if success:
        print("✅ REST Chat Endpoint Working!")
        print("The LLM is now accessible via REST API.")
        print("Open http://localhost:8000/static/workspace.html to test")
    else:
        print("❌ REST Chat Endpoint Failed")
        print("Check server logs for errors")
    print("="*80)
