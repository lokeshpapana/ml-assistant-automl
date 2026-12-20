"""
WebSocket-based conversation timing test for ML Assistant AutoML
Tests the intelligent interviewer through WebSocket with detailed logging
"""

import asyncio
import json
import time
import uuid
from datetime import datetime
from typing import Dict, List
import websockets

WS_URL = "ws://localhost:8000/ws/automl"
BASE_URL = "http://localhost:8000"

class WebSocketConversationTester:
    def __init__(self):
        self.project_id = str(uuid.uuid4())
        self.session_id = str(uuid.uuid4())
        self.conversation_log = []
        self.timing_stats = []
        self.ws = None

    async def connect(self):
        """Connect to WebSocket"""
        print("\n" + "="*80)
        print("CONNECTING TO WEBSOCKET")
        print("="*80)

        start_time = time.time()
        try:
            # Connect with project_id parameter
            url = f"{WS_URL}?project_id={self.project_id}"
            print(f"Connecting to: {url}")

            self.ws = await websockets.connect(url)
            elapsed = time.time() - start_time

            print(f"✓ Connected to WebSocket")
            print(f"⏱ Connection time: {elapsed:.3f}s")
            print(f"📋 Project ID: {self.project_id}")
            print(f"📋 Session ID: {self.session_id}")

            self.timing_stats.append({
                "action": "websocket_connection",
                "time_seconds": elapsed,
                "status": "success"
            })

            # Wait for initial snapshot
            snapshot = await self.ws.recv()
            snapshot_data = json.loads(snapshot)
            print(f"\n✓ Received initial snapshot: {snapshot_data.get('type')}")

            return True

        except Exception as e:
            elapsed = time.time() - start_time
            print(f"✗ Connection failed: {e}")
            self.timing_stats.append({
                "action": "websocket_connection",
                "time_seconds": elapsed,
                "status": "error",
                "error": str(e)
            })
            return False

    async def send_chat_message(self, message: str, step_name: str = None) -> Dict:
        """Send a chat message through WebSocket and record timing"""
        if not self.ws:
            print("✗ No active WebSocket connection")
            return None

        step_label = step_name or message[:50]
        print("\n" + "-"*80)
        print(f"USER MESSAGE: {message}")
        print(f"Timestamp: {datetime.now().strftime('%H:%M:%S.%f')[:-3]}")
        print("-"*80)

        start_time = time.time()
        message_sent_time = datetime.now()

        try:
            # Send chat message in the format the backend expects
            ws_message = {
                "event": "chat",
                "message": message,
                "project_id": self.project_id,
                "session_id": self.session_id,
                "config": {}
            }

            await self.ws.send(json.dumps(ws_message))
            print(f"✓ Message sent")

            # Wait for response with timeout
            response_received = False
            agent_response = ""
            response_data = None

            timeout_seconds = 60
            end_time = time.time() + timeout_seconds

            while time.time() < end_time:
                try:
                    # Wait for message with 1 second timeout
                    response = await asyncio.wait_for(self.ws.recv(), timeout=1.0)
                    first_response_time = time.time()
                    time_to_first_byte = first_response_time - start_time

                    response_data = json.loads(response)
                    msg_type = response_data.get("type")

                    print(f"📨 Received: {msg_type}")

                    # Look for agent response in different message types
                    if msg_type == "ack":
                        status = response_data.get("status", "")
                        detail = response_data.get("detail", "")
                        print(f"   Status: {status}")
                        if detail:
                            print(f"   Detail: {detail}")
                            agent_response = detail
                        response_received = True
                        break

                    elif msg_type == "agent_message":
                        agent_response = response_data.get("message", "")
                        print(f"   Message: {agent_response[:100]}...")
                        response_received = True
                        break

                    elif msg_type == "state_update":
                        state = response_data.get("state", {})
                        if "response" in state:
                            agent_response = state["response"]
                            print(f"   Response: {agent_response[:100]}...")
                            response_received = True
                            break

                    # Keep listening for the right message type

                except asyncio.TimeoutError:
                    # No message in last second, keep waiting
                    continue

            total_elapsed = time.time() - start_time
            response_received_time = datetime.now()

            if not response_received:
                print(f"⚠ No response received within {timeout_seconds}s timeout")
                self.timing_stats.append({
                    "action": f"message_{step_label}",
                    "time_seconds": total_elapsed,
                    "status": "timeout"
                })
                return None

            print(f"\n🤖 AGENT RESPONSE:")
            print(f"Response: {agent_response}")
            print(f"\n⏱ TIMING:")
            print(f"  - Total response time: {total_elapsed:.3f}s")

            # Log the conversation
            log_entry = {
                "step": step_label,
                "timestamp": message_sent_time.isoformat(),
                "user_message": message,
                "agent_response": agent_response,
                "response_type": response_data.get("type") if response_data else "unknown",
                "timing": {
                    "total_response_time_seconds": round(total_elapsed, 3),
                    "message_sent": message_sent_time.isoformat(),
                    "response_received": response_received_time.isoformat()
                }
            }

            self.conversation_log.append(log_entry)
            self.timing_stats.append({
                "action": f"message_{step_label}",
                "time_seconds": total_elapsed,
                "status": "success"
            })

            return log_entry

        except Exception as e:
            elapsed = time.time() - start_time
            print(f"✗ Error: {e}")
            print(f"⏱ Time elapsed: {elapsed:.3f}s")

            self.timing_stats.append({
                "action": f"message_{step_label}",
                "time_seconds": elapsed,
                "status": "exception",
                "error": str(e)
            })
            return None

    async def run_scenario_customer_churn(self):
        """Run a realistic customer churn prediction scenario"""
        print("\n" + "="*80)
        print("SCENARIO: Customer Churn Prediction for Telecom Company")
        print("="*80)
        print("User persona: Product manager at telecom company")
        print("Goal: Build ML model to predict which customers will cancel service")
        print("="*80)

        scenario_start = time.time()

        # Step 1: Initial greeting
        await asyncio.sleep(1)
        await self.send_chat_message(
            "Hi! I need help building a machine learning model",
            "1_greeting"
        )

        # Step 2: Explain the problem
        await asyncio.sleep(2)
        await self.send_chat_message(
            "We're a telecom company and we want to predict customer churn. "
            "We're losing customers and want to identify who's likely to leave "
            "so we can reach out to them proactively.",
            "2_explain_problem"
        )

        # Step 3: Provide data details
        await asyncio.sleep(2)
        await self.send_chat_message(
            "We have historical data with customer demographics, usage patterns, "
            "billing information, and customer service interactions. About 100,000 "
            "customer records with whether they churned or not.",
            "3_data_details"
        )

        # Step 4: Specify requirements
        await asyncio.sleep(2)
        await self.send_chat_message(
            "We need at least 80% accuracy. It's more important to catch customers "
            "who will churn (high recall) even if we get some false positives. "
            "The model needs to run predictions weekly.",
            "4_requirements"
        )

        # Step 5: Timeline question
        await asyncio.sleep(2)
        await self.send_chat_message(
            "How long will it take to build this model? And what algorithms "
            "would work best for this type of problem?",
            "5_timeline_question"
        )

        scenario_elapsed = time.time() - scenario_start

        print("\n" + "="*80)
        print(f"SCENARIO COMPLETED")
        print(f"Total scenario time: {scenario_elapsed:.3f}s ({scenario_elapsed/60:.2f} minutes)")
        print("="*80)

    async def run_scenario_simple_test(self):
        """Run a simple quick test scenario"""
        print("\n" + "="*80)
        print("SCENARIO: Simple Interaction Test")
        print("="*80)

        scenario_start = time.time()

        # Quick test messages
        await self.send_chat_message("Hello", "test_1_hello")
        await asyncio.sleep(2)

        await self.send_chat_message("I want to predict house prices", "test_2_goal")
        await asyncio.sleep(2)

        await self.send_chat_message("I have 1000 samples with 10 features", "test_3_data")

        scenario_elapsed = time.time() - scenario_start
        print(f"\nSimple test completed in {scenario_elapsed:.3f}s")

    def generate_timing_report(self):
        """Generate detailed timing analysis"""
        print("\n" + "="*80)
        print("TIMING ANALYSIS REPORT")
        print("="*80)

        if not self.timing_stats:
            print("No timing data collected")
            return

        # Calculate statistics
        message_times = [
            stat["time_seconds"]
            for stat in self.timing_stats
            if stat["action"].startswith("message_") and stat["status"] == "success"
        ]

        if message_times:
            avg_time = sum(message_times) / len(message_times)
            min_time = min(message_times)
            max_time = max(message_times)

            print(f"\nMessage Response Times:")
            print(f"  - Average: {avg_time:.3f}s")
            print(f"  - Minimum: {min_time:.3f}s")
            print(f"  - Maximum: {max_time:.3f}s")
            print(f"  - Total messages: {len(message_times)}")

        # Error analysis
        errors = [stat for stat in self.timing_stats if stat["status"] not in ["success", "timeout"]]
        timeouts = [stat for stat in self.timing_stats if stat["status"] == "timeout"]

        if timeouts:
            print(f"\n⏱ Timeouts: {len(timeouts)}")
            for timeout in timeouts:
                print(f"  - {timeout['action']}")

        if errors:
            print(f"\n⚠ Errors encountered: {len(errors)}")
            for error in errors:
                print(f"  - {error['action']}: {error.get('error', 'unknown')}")

        print("\n" + "-"*80)
        print("Individual Action Times:")
        print("-"*80)
        for stat in self.timing_stats:
            status_icon = "✓" if stat["status"] == "success" else ("⏱" if stat["status"] == "timeout" else "✗")
            print(f"{status_icon} {stat['action']}: {stat['time_seconds']:.3f}s")

    def save_detailed_log(self, filename: str = "websocket_conversation_log.json"):
        """Save detailed conversation log to JSON file"""
        log_data = {
            "test_metadata": {
                "timestamp": datetime.now().isoformat(),
                "project_id": self.project_id,
                "session_id": self.session_id,
                "total_messages": len(self.conversation_log),
                "websocket_url": WS_URL
            },
            "conversation": self.conversation_log,
            "timing_stats": self.timing_stats
        }

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(log_data, f, indent=2, ensure_ascii=False)

        print(f"\n📄 Detailed log saved to: {filename}")
        print(f"   File size: {len(json.dumps(log_data, indent=2))} bytes")

    def print_conversation_summary(self):
        """Print a readable conversation summary"""
        print("\n" + "="*80)
        print("CONVERSATION TRANSCRIPT")
        print("="*80)

        for i, entry in enumerate(self.conversation_log, 1):
            print(f"\n[{i}] {entry['timestamp'][:19]}")
            print(f"⏱ Response time: {entry['timing']['total_response_time_seconds']}s")
            print(f"\n👤 USER: {entry['user_message']}")
            print(f"\n🤖 AGENT: {entry['agent_response']}")
            print(f"\n📊 Type: {entry['response_type']}")
            print("-" * 80)

    async def close(self):
        """Close the WebSocket connection"""
        if self.ws:
            await self.ws.close()
            print("\n✓ WebSocket connection closed")


async def main():
    """Main test execution"""
    print("\n" + "="*80)
    print("ML ASSISTANT AUTOML - WEBSOCKET CONVERSATION TIMING TEST")
    print("="*80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Testing against: {WS_URL}")
    print("="*80)

    tester = WebSocketConversationTester()

    try:
        # Connect to WebSocket
        success = await tester.connect()
        if not success:
            print("\n✗ Failed to connect. Is the server running?")
            print(f"  Check: {BASE_URL}")
            return

        # Run scenario - choose one:
        print("\n🎬 Running SIMPLE TEST SCENARIO...")
        await tester.run_scenario_simple_test()

        # Uncomment to run full scenario:
        # print("\n🎬 Running FULL CUSTOMER CHURN SCENARIO...")
        # await tester.run_scenario_customer_churn()

        # Generate reports
        tester.print_conversation_summary()
        tester.generate_timing_report()
        tester.save_detailed_log("websocket_conversation_log.json")

        print("\n" + "="*80)
        print("TEST COMPLETED SUCCESSFULLY")
        print("="*80)
        print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    except KeyboardInterrupt:
        print("\n\n⚠ Test interrupted by user")
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        await tester.close()


if __name__ == "__main__":
    asyncio.run(main())
