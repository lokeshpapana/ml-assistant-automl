"""Intelligent AI Agent - True reasoning and adaptive behavior using LLMs.

This agent replaces the rigid rule-based logic with actual AI reasoning that can:
- Understand natural language assignments
- Analyze ML results and explain them
- Modify strategies based on what's working
- Have natural conversations about the ML process
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from backend.agents.llm import get_llm_response


class _AssignmentUnderstanding(BaseModel):
    model_config = ConfigDict(extra="ignore")

    objective: str
    task_type: Literal["classification", "regression", "unknown"] = "unknown"
    target_column: str | None = None
    success_metric: str | None = None
    target_value: str | int | float | None = None
    strategy: str = ""
    reasoning: str = ""
    warnings: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    needs_clarification: bool = False


class _ModelSuggestion(BaseModel):
    model_config = ConfigDict(extra="ignore")

    recommended_model: str
    reasoning: str
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    expected_improvement: str | None = None


class _FeatureSuggestion(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    operation: str
    columns: list[str] = Field(default_factory=list)
    reasoning: str


def _parse_model_json(response: str) -> Any:
    """Parse a complete JSON response, allowing only a surrounding code fence."""
    raw = str(response or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
    return json.loads(raw)


class IntelligentAgent:
    """AI-powered agent that reasons about ML experiments and adapts strategies."""

    def __init__(self, role: str = "ml_advisor"):
        """Initialize the intelligent agent.

        Args:
            role: The agent's specialty (ml_advisor, data_analyst, feature_engineer)
        """
        self.role = role
        self.conversation_history: list[dict[str, str]] = []
        self.context: dict[str, Any] = {}

    def understand_assignment(self, user_input: str, project_context: dict[str, Any]) -> dict[str, Any]:
        """Use LLM to deeply understand what the user wants to achieve.

        Args:
            user_input: User's natural language description
            project_context: Available dataset, previous runs, constraints

        Returns:
            Structured understanding with goals, constraints, and strategy
        """
        system_prompt = f"""You are an expert ML advisor. Your role is to understand what the user wants to achieve
and translate it into a concrete ML strategy.

Analyze the user's request and the project context, then provide:
1. The core ML objective (classification/regression, what to predict)
2. Success criteria (what metric, what threshold)
3. Key constraints (time, data size, interpretability needs)
4. Recommended initial approach
5. Potential challenges to watch for

        Explain your reasoning briefly. Ask when important information is missing."""

        user_prompt = f"""User's request: "{user_input}"

Project context:
{json.dumps(project_context, indent=2)}

Please analyze this request and provide a structured plan. Format your response as JSON with these keys:
- objective: Clear statement of the ML goal
- task_type: "classification" or "regression"
- target_column: Which column to predict (or null if needs detection)
- success_metric: Which metric to optimize
- target_value: What value to achieve
- strategy: Your recommended approach
- reasoning: Why this approach makes sense
- warnings: Potential issues to watch for
- questions: Anything unclear that needs user clarification
"""

        try:
            response = get_llm_response(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.3  # Lower for more focused analysis
            )

            try:
                understanding = _AssignmentUnderstanding.model_validate(
                    _parse_model_json(response)
                ).model_dump()
            except (json.JSONDecodeError, ValidationError, TypeError):
                understanding = {
                    "objective": user_input,
                    "task_type": "unknown",
                    "target_column": None,
                    "success_metric": None,
                    "target_value": None,
                    "strategy": "Start with a measured baseline after confirming the target.",
                    "reasoning": "The model response did not match the required plan format.",
                    "warnings": [],
                    "questions": ["Which column should the model predict?"],
                    "needs_clarification": True,
                }

            self.context["last_understanding"] = understanding
            return understanding

        except Exception:
            # Fallback to basic extraction
            return {
                "objective": user_input,
                "task_type": "unknown",
                "strategy": "Start with a measured baseline after confirming the target.",
                "reasoning": "The configured language model is unavailable.",
                "questions": ["Which column should the model predict?"],
                "needs_clarification": True,
            }

    def analyze_results(
        self,
        iterations: list[dict[str, Any]],
        best_model: dict[str, Any] | None,
        target_spec: dict[str, Any]
    ) -> dict[str, str]:
        """Use LLM to deeply analyze experiment results and provide insights.

        Args:
            iterations: All training iterations with metrics
            best_model: Best performing model
            target_spec: What we were trying to achieve

        Returns:
            Human-readable analysis with insights and recommendations
        """
        system_prompt = """You are an expert ML analyst. Your role is to analyze experiment results,
explain what happened, why it happened, and what to do next.

Treat the supplied run data as the only source of experimental facts. Do not invent metric values,
model results, dataset properties, or claims that the target was met. Say when evidence is missing.

Provide insights that a data scientist would want to know:
- Which models performed well and why
- What patterns emerged across iterations
- Whether the target was met and what that means
- What to try next to improve results
- Any red flags or concerns

Be conversational, insightful, and actionable. Avoid jargon when simpler words work."""

        # Prepare iteration summary
        iteration_summary = []
        for it in iterations[:10]:  # Last 10 iterations
            iteration_summary.append({
                "iteration": it.get("iteration"),
                "model": it.get("model"),
                "target_metric": it.get("target_metric"),
                "training_time": it.get("training_time_seconds")
            })

        user_prompt = f"""I just completed an ML experiment. Here are the results:

**Goal:** Achieve {target_spec.get('metric')} {target_spec.get('op')} {target_spec.get('value')}

**Iterations completed:** {len(iterations)}

**Recent iterations:**
{json.dumps(iteration_summary, indent=2)}

**Best model:**
{json.dumps(best_model, indent=2) if best_model else "None yet"}

Please analyze these results and tell me:
1. What happened? (Did we meet the goal? What worked well?)
2. Why did these results occur? (What patterns do you see?)
3. What should I do next? (Concrete recommendations)
4. Any concerns or warnings?

Be conversational and insightful."""

        try:
            analysis = get_llm_response(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.5  # Balanced for analysis
            )

            return {
                "analysis": analysis,
                "summary": self._extract_summary(analysis),
                "recommendations": self._extract_recommendations(analysis)
            }

        except Exception:
            return {
                "analysis": "Analysis unavailable because the configured language model could not respond.",
                "summary": "Could not analyze results",
                "recommendations": "Review results manually"
            }

    def suggest_next_model(
        self,
        iterations: list[dict[str, Any]],
        available_models: list[str],
        target_spec: dict[str, Any]
    ) -> dict[str, Any]:
        """Intelligently suggest which model to try next based on results so far.

        Instead of following a fixed ladder, the AI reasons about what to try.
        """
        system_prompt = """You are an expert ML strategist. Based on experiment results so far,
suggest which model to try next and why.

Consider:
- Which models have performed well vs poorly
- Patterns in the data (from previous iterations)
- Time constraints and model complexity
- The gap between current performance and target

Recommend the model most likely to improve results."""

        results_summary = []
        for it in iterations[-5:]:  # Last 5 iterations
            results_summary.append({
                "model": it.get("model"),
                "metric": it.get("target_metric"),
                "time": it.get("training_time_seconds")
            })

        user_prompt = f"""**Goal:** {target_spec.get('metric')} {target_spec.get('op')} {target_spec.get('value')}

**Models tried so far:**
{json.dumps(results_summary, indent=2)}

**Available models:** {', '.join(available_models)}

**Current best:** {iterations[-1].get('target_metric') if iterations else 'None'}

Which model should I try next and why? Consider:
1. What patterns have emerged?
2. Which model is most likely to improve?
3. Any hyperparameters to focus on?

Format as JSON:
{{
  "recommended_model": "model_name",
  "reasoning": "why this model",
  "hyperparameters": {{"key": "value"}},
  "expected_improvement": "what to expect"
}}
"""

        try:
            response = get_llm_response(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.4
            )

            suggestion = _ModelSuggestion.model_validate(
                _parse_model_json(response)
            ).model_dump()
            if suggestion["recommended_model"] not in available_models:
                raise ValueError("The suggested model is not in the available model list")

            return suggestion

        except Exception:
            return {
                "recommended_model": available_models[0] if available_models else "random_forest",
                "reasoning": "The suggestion could not be validated; using the first available model.",
                "hyperparameters": {}
            }

    def explain_feature_importance(
        self,
        feature_importance: dict[str, float],
        feature_descriptions: dict[str, str] | None = None
    ) -> str:
        """Generate natural language explanation of feature importance.

        Args:
            feature_importance: Dict of feature names to importance scores
            feature_descriptions: Optional descriptions of what features mean

        Returns:
            Human-readable explanation
        """
        system_prompt = """You are explaining ML model features to a user who wants to understand
what drives predictions.

Explain feature importance in plain language:
- What the top features are
- What they might mean for the problem
- Any surprising or interesting patterns
- Practical implications

Be conversational and insightful, not just listing numbers."""

        # Get top 10 features
        sorted_features = sorted(
            feature_importance.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:10]

        user_prompt = f"""The model found these features most important:

{chr(10).join([f'- {name}: {score:.4f}' for name, score in sorted_features])}

{f"Feature descriptions: {json.dumps(feature_descriptions, indent=2)}" if feature_descriptions else ""}

Please explain what this means in plain language. What's driving the model's predictions?"""

        try:
            explanation = get_llm_response(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.6  # More creative for explanations
            )
            return explanation
        except Exception as e:
            # Fallback to basic explanation
            top_3 = sorted_features[:3]
            return f"The top 3 most important features are: {', '.join([f[0] for f in top_3])}. These features have the strongest influence on predictions."

    def answer_question(
        self,
        question: str,
        context: dict[str, Any]
    ) -> str:
        """Answer user questions about the ML process using current context.

        This enables true conversational AI during training.
        """
        system_prompt = """You are an ML assistant helping a user understand their experiment.

Answer questions clearly and helpfully:
- Use the provided context (current status, results, etc.)
- Explain technical concepts when needed
- Provide actionable insights
- Admit when you don't know

Be conversational, accurate, and helpful."""

        user_prompt = f"""User question: "{question}"

Current context:
{json.dumps(context, indent=2)}

Please answer their question based on the context."""

        try:
            answer = get_llm_response(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.5
            )

            # Add to conversation history
            self.conversation_history.append({
                "question": question,
                "answer": answer
            })

            return answer
        except Exception as e:
            return f"I'm having trouble answering that right now: {str(e)}. Could you rephrase your question?"

    def suggest_feature_engineering(
        self,
        dataset_info: dict[str, Any],
        current_performance: float,
        target_performance: float
    ) -> dict[str, Any]:
        """Suggest feature engineering strategies using AI reasoning.

        Args:
            dataset_info: Information about the dataset
            current_performance: Current best metric
            target_performance: What we're trying to achieve

        Returns:
            Suggested features with reasoning
        """
        system_prompt = """You are a feature engineering expert. Suggest new features that could
improve model performance.

Consider:
- The gap between current and target performance
- Characteristics of the data
- Common feature engineering techniques
- Domain knowledge when applicable

Suggest 3-5 specific features that are likely to help."""

        user_prompt = f"""**Dataset:** {dataset_info.get('rows')} rows, {len(dataset_info.get('columns', []))} columns

**Columns:** {', '.join(dataset_info.get('columns', [])[:20])}

**Current performance:** {current_performance:.4f}
**Target:** {target_performance:.4f}
**Gap:** {target_performance - current_performance:.4f}

What feature engineering would you recommend? Suggest specific features and explain why each would help.

Format as JSON array:
[
  {{
    "name": "feature_name",
    "operation": "ratio/interaction/binning/etc",
    "columns": ["col1", "col2"],
    "reasoning": "why this helps"
  }}
]
"""

        try:
            response = get_llm_response(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.5
            )

            suggestions = TypeAdapter(list[_FeatureSuggestion]).validate_python(
                _parse_model_json(response)
            )
            available_columns = {
                str(column) for column in dataset_info.get("columns", [])
            }
            suggestions = [
                item.model_dump()
                for item in suggestions
                if set(item.columns).issubset(available_columns)
            ]

            return {
                "suggestions": suggestions,
                "count": len(suggestions),
                "reasoning": "Validated advisory suggestions; no feature is applied automatically."
            }

        except Exception:
            return {
                "suggestions": [],
                "count": 0,
                "reasoning": "No validated feature suggestions are available right now."
            }

    def _extract_summary(self, analysis: str) -> str:
        """Extract a brief summary from detailed analysis."""
        # Take first few sentences
        sentences = analysis.split('. ')
        return '. '.join(sentences[:2]) + '.' if sentences else analysis[:200]

    def _extract_recommendations(self, analysis: str) -> list[str]:
        """Extract action items from analysis."""
        # Look for bullet points or numbered items
        recommendations = []
        for line in analysis.split('\n'):
            line = line.strip()
            if line.startswith(('-', '•', '*')) or (line and line[0].isdigit() and '. ' in line):
                recommendations.append(line.lstrip('-•*0123456789. '))

        return recommendations[:3]  # Top 3
