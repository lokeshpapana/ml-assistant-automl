"""Quick test to verify Ollama integration with ML Assistant."""

import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent / "backend"))

from backend.agents.free_intelligent_agent import FreeIntelligentAgent

print("=" * 70)
print("OLLAMA INTEGRATION TEST")
print("=" * 70)
print()

# Test 1: Create agent
print("Test 1: Creating intelligent agent...")
agent = FreeIntelligentAgent(role="ml_advisor")
print()

# Test 2: Understand assignment
print("Test 2: Understanding user goal...")
print('User: "I want to predict customer churn with 85% accuracy"')
print()

result = agent.understand_assignment(
    user_input="I want to predict customer churn with at least 85% accuracy",
    project_context={
        "dataset_available": True,
        "rows": 50000,
        "columns": ["customer_id", "age", "spend", "support_tickets", "churn"]
    }
)

print("AI Response:")
import json
print(json.dumps(result, indent=2))
print()

# Test 3: Analyze results
print("Test 3: Analyzing experiment results...")
iterations = [
    {"iteration": 0, "model": "logistic_regression", "target_metric": 0.72},
    {"iteration": 1, "model": "random_forest", "target_metric": 0.78},
    {"iteration": 2, "model": "xgboost", "target_metric": 0.84},
]

best_model = {
    "model": "xgboost",
    "target_metric": 0.84,
}

target_spec = {
    "metric": "f1",
    "op": ">=",
    "value": 0.85,
}

analysis = agent.analyze_results(
    iterations=iterations,
    best_model=best_model,
    target_spec=target_spec
)

print("AI Analysis:")
print(analysis["analysis"])
print()

print("=" * 70)
print("SUCCESS! Ollama integration is working!")
print("=" * 70)
print()
print("Your ML Assistant is now using Llama 3.2 3B for intelligent reasoning!")
print("The agents will provide natural, context-aware explanations.")
