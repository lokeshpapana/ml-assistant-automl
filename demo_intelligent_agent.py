"""Demo script showing the FREE Intelligent AI Agent in action.

Run this to see how the AI agent reasons, analyzes, and converses.
Works with Ollama (local LLMs) or rule-based fallback - 100% FREE!
"""

import json
import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent / "backend"))

from backend.agents.free_intelligent_agent import FreeIntelligentAgent as IntelligentAgent


def demo_1_understand_assignment():
    """Demo: AI understands natural language goals."""
    print("=" * 70)
    print("DEMO 1: Understanding User Goals")
    print("=" * 70)

    agent = IntelligentAgent(role="ml_advisor")

    user_inputs = [
        "I want to predict customer churn with at least 85% accuracy",
        "Help me forecast sales for next quarter",
        "Classify these emails as spam or not spam, need 95% precision"
    ]

    for user_input in user_inputs:
        print(f"\n📝 User: \"{user_input}\"\n")

        understanding = agent.understand_assignment(
            user_input=user_input,
            project_context={
                "dataset_available": True,
                "rows": 50000,
                "columns": ["customer_id", "age", "spend", "support_tickets", "churn"]
            }
        )

        print("🤖 AI Understanding:")
        print(json.dumps(understanding, indent=2))
        print("\n" + "-" * 70)


def demo_2_analyze_results():
    """Demo: AI analyzes experiment results with insights."""
    print("\n" + "=" * 70)
    print("DEMO 2: Analyzing Experiment Results")
    print("=" * 70)

    agent = IntelligentAgent(role="ml_advisor")

    iterations = [
        {"iteration": 0, "model": "logistic_regression", "target_metric": 0.72, "training_time_seconds": 5},
        {"iteration": 1, "model": "random_forest", "target_metric": 0.78, "training_time_seconds": 25},
        {"iteration": 2, "model": "xgboost", "target_metric": 0.84, "training_time_seconds": 35},
        {"iteration": 3, "model": "lightgbm", "target_metric": 0.86, "training_time_seconds": 30},
    ]

    best_model = {
        "model": "lightgbm",
        "target_metric": 0.86,
        "feature_importance": {
            "account_age": 0.23,
            "avg_monthly_spend": 0.19,
            "support_tickets": 0.15
        }
    }

    target_spec = {
        "metric": "f1",
        "op": ">=",
        "value": 0.85,
        "direction": "maximize"
    }

    print("\n📊 Experiment Summary:")
    print(f"- Iterations: {len(iterations)}")
    print(f"- Target: F1 >= 0.85")
    print(f"- Best Model: LightGBM (F1 = 0.86)")
    print(f"\n🤖 AI Analysis:\n")

    analysis = agent.analyze_results(
        iterations=iterations,
        best_model=best_model,
        target_spec=target_spec
    )

    print(analysis["analysis"])
    print("\n" + "-" * 70)


def demo_3_suggest_next_model():
    """Demo: AI strategically suggests which model to try next."""
    print("\n" + "=" * 70)
    print("DEMO 3: Smart Model Selection")
    print("=" * 70)

    agent = IntelligentAgent(role="ml_advisor")

    iterations = [
        {"model": "logistic_regression", "target_metric": 0.72, "training_time_seconds": 5},
        {"model": "random_forest", "target_metric": 0.78, "training_time_seconds": 25},
        {"model": "xgboost", "target_metric": 0.84, "training_time_seconds": 35},
    ]

    available_models = ["lightgbm", "gradient_boosting", "neural_network", "svm"]

    target_spec = {
        "metric": "f1",
        "op": ">=",
        "value": 0.85,
        "direction": "maximize"
    }

    print("\n📈 Current Progress:")
    for it in iterations:
        print(f"  - {it['model']}: {it['target_metric']:.2f}")

    print(f"\n🎯 Target: F1 >= 0.85")
    print(f"📦 Available: {', '.join(available_models)}")

    print(f"\n🤖 AI Recommendation:\n")

    suggestion = agent.suggest_next_model(
        iterations=iterations,
        available_models=available_models,
        target_spec=target_spec
    )

    print(json.dumps(suggestion, indent=2))
    print("\n" + "-" * 70)


def demo_4_explain_features():
    """Demo: AI explains feature importance in plain language."""
    print("\n" + "=" * 70)
    print("DEMO 4: Feature Importance Explanation")
    print("=" * 70)

    agent = IntelligentAgent(role="ml_advisor")

    feature_importance = {
        "account_age": 0.23,
        "avg_monthly_spend": 0.19,
        "support_tickets": 0.15,
        "last_login_days": 0.12,
        "num_purchases": 0.10,
        "age": 0.05,
        "location": 0.03,
        "gender": 0.02
    }

    print("\n📊 Feature Importance Scores:")
    for feat, score in list(feature_importance.items())[:5]:
        print(f"  - {feat}: {score:.2f}")

    print(f"\n🤖 AI Explanation:\n")

    explanation = agent.explain_feature_importance(
        feature_importance=feature_importance
    )

    print(explanation)
    print("\n" + "-" * 70)


def demo_5_answer_questions():
    """Demo: AI answers user questions conversationally."""
    print("\n" + "=" * 70)
    print("DEMO 5: Conversational Q&A")
    print("=" * 70)

    agent = IntelligentAgent(role="ml_advisor")

    questions = [
        "Why is XGBoost taking so long to train?",
        "What's the difference between F1 and accuracy?",
        "Should I add more data or more features?"
    ]

    context = {
        "current_model": "xgboost",
        "training_time": 45,
        "dataset_rows": 50000,
        "n_features": 120,
        "current_metric": 0.84,
        "target_metric": 0.85
    }

    for question in questions:
        print(f"\n👤 User: \"{question}\"\n")

        answer = agent.answer_question(
            question=question,
            context=context
        )

        print(f"🤖 AI: {answer}")
        print("\n" + "-" * 70)


def demo_6_feature_engineering():
    """Demo: AI suggests strategic feature engineering."""
    print("\n" + "=" * 70)
    print("DEMO 6: AI-Suggested Feature Engineering")
    print("=" * 70)

    agent = IntelligentAgent(role="ml_advisor")

    dataset_info = {
        "rows": 50000,
        "columns": ["customer_id", "account_age", "avg_monthly_spend",
                   "support_tickets", "last_login", "num_purchases"]
    }

    current_performance = 0.82
    target_performance = 0.85

    print(f"\n📊 Situation:")
    print(f"  - Current F1: {current_performance}")
    print(f"  - Target F1: {target_performance}")
    print(f"  - Gap: {target_performance - current_performance:.2f}")
    print(f"  - Columns: {len(dataset_info['columns'])}")

    print(f"\n🤖 AI Feature Engineering Suggestions:\n")

    suggestions = agent.suggest_feature_engineering(
        dataset_info=dataset_info,
        current_performance=current_performance,
        target_performance=target_performance
    )

    print(json.dumps(suggestions, indent=2))
    print("\n" + "-" * 70)


def main():
    """Run all demos."""
    print("\n" + "=" * 70)
    print("🧠 FREE INTELLIGENT AI AGENT DEMO")
    print("=" * 70)
    print("\nThis demo shows how the AI agent reasons and analyzes:")
    print("  1. Understand natural language goals")
    print("  2. Analyze results with deep insights")
    print("  3. Suggest models strategically")
    print("  4. Explain features in plain language")
    print("  5. Answer questions conversationally")
    print("  6. Suggest feature engineering")
    print("\n" + "=" * 70)

    print("\n💰 100% FREE - Two modes:")
    print("   📦 Ollama (local LLM): Better quality, install from https://ollama.ai")
    print("   🔧 Rule-based: Works immediately, no setup required")
    print("\n   Current mode will be detected automatically!")
    print("\n" + "=" * 70)

    input("\nPress Enter to start demos...")

    try:
        demo_1_understand_assignment()
        input("\nPress Enter for next demo...")

        demo_2_analyze_results()
        input("\nPress Enter for next demo...")

        demo_3_suggest_next_model()
        input("\nPress Enter for next demo...")

        demo_4_explain_features()
        input("\nPress Enter for next demo...")

        demo_5_answer_questions()
        input("\nPress Enter for next demo...")

        demo_6_feature_engineering()

        print("\n" + "=" * 70)
        print("✅ ALL DEMOS COMPLETE!")
        print("=" * 70)
        print("\nThe FREE AI agent demonstrated:")
        print("  ✓ Natural language understanding")
        print("  ✓ Deep result analysis")
        print("  ✓ Strategic model selection")
        print("  ✓ Conversational explanations")
        print("  ✓ Smart feature engineering")
        print("\n💰 Cost: $0.00 forever! 🎉")
        print("\nTo upgrade to Ollama (better quality):")
        print("  1. Run: setup_free_ai.bat")
        print("  2. Or install manually: https://ollama.ai")
        print("  3. Download model: ollama pull llama3.2:3b")

    except KeyboardInterrupt:
        print("\n\nDemo interrupted.")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        print("\nIf you see an error, that's okay!")
        print("The agent falls back to rule-based mode automatically.")


if __name__ == "__main__":
    main()
