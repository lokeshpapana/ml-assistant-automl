"""Intelligent conversational interviewer using the shared LLM provider.

Natural, free-flowing conversation that gathers project requirements organically.
No rigid state machine - just guided conversation toward missing information.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from backend.agents.llm import BaseLLM, get_llm
from backend.agents.common import Requirements, parse_target_spec


@dataclass
class ConversationState:
    """Tracks what we know and what we still need."""
    goal: str | None = None
    task_type: str | None = None  # classification, regression, etc.
    metric: str | None = None
    target_value: float | None = None
    target_column: str | None = None
    data_source: str | None = None
    max_rows: int | None = None
    confirmed: bool = False

    def missing_info(self) -> list[str]:
        """What information is still needed?"""
        missing = []
        if not self.goal:
            missing.append("project goal")
        if not self.metric:
            missing.append("success metric")
        if not self.target_value:
            missing.append("target value")
        if not self.data_source:
            missing.append("data source")
        return missing

    def is_complete(self) -> bool:
        """Do we have everything needed?"""
        return not self.missing_info()


class IntelligentInterviewerAgent:
    """Natural conversational interviewer using the configured shared provider."""

    def __init__(self, model: str | None = None, llm: BaseLLM | None = None):
        """Initialize the intelligent interviewer.

        Args:
            model: Optional model override for the configured provider.
        """
        self.llm = llm or get_llm(model_override=model)
        self.model = getattr(self.llm, "model", None)
        self.state = ConversationState()
        self.conversation_history: list[dict[str, str]] = []

    def chat(self, user_message: str) -> str:
        """Have a natural conversation with the user.

        Args:
            user_message: What the user said

        Returns:
            Agent's response
        """
        # Add to history
        self.conversation_history.append({"role": "user", "content": user_message})

        # Extract information from message
        self._extract_info(user_message)

        # Generate response
        response = self._generate_llm_response(user_message)

        # Add to history
        self.conversation_history.append({"role": "assistant", "content": response})

        return response

    def _extract_info(self, message: str) -> None:
        """Extract project information from user message."""
        lower = message.lower()

        # Extract goal (save the original message if it looks like a goal)
        if any(word in lower for word in ["predict", "forecast", "classify", "detect", "identify", "want to", "need to"]):
            if not self.state.goal or len(message) > 20:
                self.state.goal = message

        # Detect task type
        if any(word in lower for word in ["classify", "classification", "category", "class"]):
            self.state.task_type = "classification"
        elif any(word in lower for word in ["predict", "forecast", "regression", "continuous"]):
            self.state.task_type = "regression"

        # Extract metric
        metrics = {
            "accuracy": ["accuracy", "acc"],
            "f1": ["f1", "f1-score", "f1 score"],
            "precision": ["precision"],
            "recall": ["recall"],
            "auc": ["auc", "roc", "roc-auc"],
            "rmse": ["rmse", "root mean square"],
            "mae": ["mae", "mean absolute"],
            "r2": ["r2", "r-squared", "r squared"],
        }
        for metric_name, keywords in metrics.items():
            if any(kw in lower for kw in keywords):
                self.state.metric = metric_name
                break

        # Extract target value (look for numbers with % or decimals)
        # "85% accuracy" or "accuracy of 0.85" or "f1 >= 0.9"
        import re

        # Try percentage first
        pct_match = re.search(r'(\d+)\s*%', message)
        if pct_match:
            self.state.target_value = float(pct_match.group(1)) / 100

        # Try decimal
        if not self.state.target_value:
            decimal_match = re.search(r'(?:>=|>|at least|above)\s*(\d*\.\d+)', lower)
            if decimal_match:
                self.state.target_value = float(decimal_match.group(1))

        # Extract data source
        if any(word in lower for word in ["csv", "upload", "file", "my data"]):
            self.state.data_source = "upload"
        elif any(word in lower for word in ["synthetic", "generate", "demo", "sample"]):
            self.state.data_source = "synthetic"
        elif any(word in lower for word in ["kaggle"]):
            self.state.data_source = "kaggle"
        elif any(word in lower for word in ["openml", "search", "find dataset"]):
            self.state.data_source = "openml"

        # Extract max rows
        rows_match = re.search(r'(\d+)k?\s*(?:rows|samples|records)', lower)
        if rows_match:
            num = int(rows_match.group(1))
            if 'k' in lower:
                num *= 1000
            self.state.max_rows = num

        # Extract target column
        target_match = re.search(r'(?:target|label|predict)\s+(?:column\s+)?(?:is\s+)?[\'""]?(\w+)[\'""]?', lower)
        if target_match:
            self.state.target_column = target_match.group(1)

        # Check for confirmation
        if any(word in lower for word in ["yes", "confirm", "start", "go", "begin", "let's", "ok", "sure"]):
            if self.state.is_complete():
                self.state.confirmed = True

    def _generate_llm_response(self, user_message: str) -> str:
        """Generate a natural-language response through the shared provider."""

        # Build the system prompt
        system_prompt = f"""You are a helpful ML project assistant conducting a friendly interview to gather project requirements.

**Your Goal:** Understand what the user wants to build and gather these details:
1. Project goal (what to predict/classify)
2. Success metric (accuracy, f1, rmse, etc.)
3. Target value (e.g., 85% accuracy, f1 >= 0.9)
4. Data source (upload CSV, generate synthetic, use existing)

**Current Understanding:**
- Goal: {self.state.goal or "Not specified yet"}
- Metric: {self.state.metric or "Not specified"}
- Target: {self.state.target_value or "Not specified"}
- Data source: {self.state.data_source or "Not specified"}

**Missing:** {', '.join(self.state.missing_info()) if self.state.missing_info() else "Nothing - ready to confirm!"}

**Guidelines:**
- Be conversational and friendly
- Don't repeat information you already have
- Ask about ONE missing piece at a time
- If user says something unrelated, gently guide back to project details
- When you have everything, summarize and ask for confirmation
- Keep responses SHORT (1-2 sentences)

Respond naturally, focusing on gathering any missing information."""

        try:
            messages = [{"role": "system", "content": system_prompt}]
            messages.extend(self.conversation_history[-8:])
            response = self.llm.chat(
                messages,
                temperature=0.3,
                max_tokens=150,
                timeout=15,
            )
            if response and str(response).strip():
                return str(response).strip()
        except Exception:  # noqa: BLE001 - deterministic interview fallback stays available
            return self._generate_fallback_response(user_message)
        return self._generate_fallback_response(user_message)

    def _generate_fallback_response(self, user_message: str) -> str:
        """Generate response without LLM (fallback)."""

        # If complete, ask for confirmation
        if self.state.is_complete():
            return f"""Great! Let me confirm what we have:

📋 Project Goal: {self.state.goal}
📊 Success Metric: {self.state.metric} >= {self.state.target_value}
💾 Data Source: {self.state.data_source}

Ready to start? (Type 'yes' to begin)"""

        # Ask for missing information
        missing = self.state.missing_info()

        if "project goal" in missing:
            return "Hi! What would you like to predict or classify? (For example: 'predict customer churn' or 'classify sentiment')"

        if "success metric" in missing:
            return f"Got it! What metric should we optimize for? (Common options: accuracy, f1-score, rmse, r2)"

        if "target value" in missing:
            return f"What's your target {self.state.metric}? (For example: 85% or 0.85)"

        if "data source" in missing:
            return "Where will the data come from? (Options: upload CSV, generate synthetic data, search online datasets)"

        return "I'm here to help you set up your ML project! What would you like to build?"

    def get_requirements(self) -> Requirements | None:
        """Convert conversation to Requirements object.

        Returns:
            Requirements object if complete, None otherwise
        """
        if not self.state.confirmed:
            return None

        # Build target spec
        target_spec = None
        if self.state.metric and self.state.target_value:
            target_spec = {
                "metric": self.state.metric,
                "value": self.state.target_value,
                "op": ">=",
                "direction": "maximize" if self.state.metric in ["accuracy", "f1", "precision", "recall", "auc", "r2"] else "minimize"
            }

        target = parse_target_spec(target_spec)
        return Requirements(
            goal=self.state.goal or "ML project",
            metric_expr=(
                f"{target.metric} {target.op} {target.value}"
                if target_spec
                else ""
            ),
            metric=target.metric,
            target_value=target.value,
            direction=target.direction,
            max_rows=self.state.max_rows or 50000,
            dataset_source=self.state.data_source or "synthetic",
            target_column=self.state.target_column,
        )

    def is_complete(self) -> bool:
        """Check if we have all information and confirmation."""
        return self.state.confirmed

    def reset(self) -> None:
        """Reset conversation state."""
        self.state = ConversationState()
        self.conversation_history = []
