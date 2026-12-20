"""Test the intelligent conversational interviewer."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "backend"))

from backend.agents.intelligent_interviewer import IntelligentInterviewerAgent

print("=" * 70)
print("INTELLIGENT INTERVIEWER TEST")
print("=" * 70)
print()

# Create interviewer
interviewer = IntelligentInterviewerAgent()

# Simulate conversation
messages = [
    "Hi",
    "I want to predict customer churn",
    "I want 85% accuracy",
    "I'll upload a CSV file",
    "Yes, start training"
]

for msg in messages:
    print(f"You: {msg}")
    response = interviewer.chat(msg)
    print(f"AI: {response}")
    print()

    if interviewer.is_complete():
        print("Interview complete!")
        req = interviewer.get_requirements()
        print(f"Requirements: {req}")
        break

print("=" * 70)
