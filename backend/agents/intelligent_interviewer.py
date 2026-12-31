"""Intelligent conversational interviewer using the shared LLM provider.

Natural, free-flowing conversation that gathers project requirements organically.
No rigid state machine - just guided conversation toward missing information.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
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


class _SimpleSession:
    """Lightweight session wrapper exposing ``.stage`` for orchestrator
    compatibility with ``InterviewerAgent.session``."""

    def __init__(self, state: ConversationState) -> None:
        self._state = state

    @property
    def stage(self) -> str:
        if self._state.confirmed:
            return "confirm"
        missing = self._state.missing_info()
        if not self._state.goal:
            return "goal"
        if not self._state.metric:
            return "metric"
        if not self._state.data_source:
            return "source"
        if not self._state.max_rows:
            return "rows"
        if not self._state.target_column:
            return "target_column"
        return "confirm"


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

    @property
    def requirements(self) -> Requirements:
        """Return a Requirements object built from current conversation state,
        matching ``InterviewerAgent.requirements`` so the orchestrator can
        access it uniformly regardless of interviewer type."""
        target_spec = None
        if self.state.metric and self.state.target_value:
            target_spec = {
                "metric": self.state.metric,
                "value": self.state.target_value,
                "op": ">=",
                "direction": "maximize" if self.state.metric in ["accuracy", "f1", "precision", "recall", "auc", "r2"] else "minimize"
            }

        target = parse_target_spec(target_spec) if target_spec else None
        return Requirements(
            goal=self.state.goal or "",
            target_column=self.state.target_column,
            task_type=self.state.task_type or "auto",
            metric_expr=(
                f"{target.metric} {target.op} {target.value}"
                if target_spec
                else ""
            ),
            metric=target.metric if target else "accuracy",
            target_value=target.value if target else 0.85,
            direction=target.direction if target else "maximize",
            max_rows=self.state.max_rows or 50000,
            dataset_source=self.state.data_source or "synthetic",
            confirm=self.state.confirmed,
        )

    def is_confirmed(self) -> bool:
        """Check if the interview is complete and confirmed, matching
        ``InterviewerAgent.is_confirmed()`` so the orchestrator can call it
        uniformly regardless of interviewer type."""
        return bool(
            self.state.confirmed
            and self.state.is_complete()
        )

    def is_complete(self) -> bool:
        """Check if we have all information and confirmation."""
        return self.state.confirmed

    def confirm_summary(self) -> str:
        """Return a human-readable confirmation summary of the gathered
        requirements, matching ``InterviewerAgent.confirm_summary()`` so the
        orchestrator can call it uniformly regardless of interviewer type."""
        req = self.requirements
        if req.metric_expr:
            metric_desc = req.metric_expr
        else:
            metric_desc = (
                f"{req.metric} {'>=' if req.direction == 'maximize' else '<='} {req.target_value}"
            )
        return (
            f"Requirements confirmed:\n"
            f"  • Goal: {req.goal or '(auto)'}\n"
            f"  • Task: {req.task_type}\n"
            f"  • Target column: {req.target_column or 'auto-detect'}\n"
            f"  • Target: {metric_desc}\n"
            f"  • Dataset: {req.dataset_source}"
            f"{f' ({req.dataset_path})' if req.dataset_path else ''}"
            f"{f' query={req.dataset_query}' if req.dataset_query else ''}\n"
            f"  • Max rows: {req.max_rows:,}\n"
            f"  • Max iterations: {req.max_iterations}\n"
            f"Reply 'start' to approve this brief and launch the run."
        )

    # ------------------------------------------------------------------ compatibility attributes
    # These mirror ``InterviewerAgent`` so the orchestrator can treat both
    # interviewer types uniformly.

    @property
    def session(self) -> Any:
        """Lightweight session object exposing ``.stage`` for the orchestrator."""
        return _SimpleSession(self.state)

    @property
    def awaiting(self) -> str:
        """Current interview stage (goal/metric/source/rows/target_column/confirm)."""
        if self.state.confirmed:
            return "confirm"
        missing = self.state.missing_info()
        if not self.state.goal:
            return "goal"
        if not self.state.metric:
            return "metric"
        if not self.state.data_source:
            return "source"
        if not self.state.max_rows:
            return "rows"
        if not self.state.target_column:
            return "target_column"
        return "confirm"

    @awaiting.setter
    def awaiting(self, value: str) -> None:
        """Setter kept for orchestrator compatibility; stage is derived from state."""
        pass

    memory: dict[str, Any] = field(default_factory=dict)
    pending_action: dict[str, Any] | None = None

    # ------------------------------------------------------------------ compatibility methods

    def ingest_form(self, data: dict[str, Any]) -> str:
        """Populate requirements from a form dict (orchestrator compatibility).

        Updates conversation state from form fields and returns a confirmation
        summary.
        """
        req = self.requirements
        goal = data.get("goal") or req.goal or ""
        if goal:
            self.state.goal = goal.strip()
        metric_expr = data.get("metric") or data.get("metric_expr") or ""
        if metric_expr:
            self.state.metric = metric_expr.split()[0] if metric_expr.split() else "accuracy"
            try:
                self.state.target_value = float(metric_expr.split()[-1]) if metric_expr.split()[-1].replace(".", "", 1).isdigit() else 0.85
            except (ValueError, IndexError):
                self.state.target_value = 0.85
        src = data.get("dataset_source") or ""
        if src:
            self.state.data_source = src.strip().lower()
        path = data.get("dataset_path") or ""
        if path:
            pass  # stored via memory
        rows = data.get("max_rows") or 0
        try:
            self.state.max_rows = int(rows)
        except (TypeError, ValueError):
            pass
        col = data.get("target_column") or ""
        if col:
            self.state.target_column = col.strip()
        self.state.confirmed = False
        return self.confirm_summary()

    def set_dataset_context(self, ctx: dict[str, Any] | None) -> None:
        """Store dataset context (orchestrator compatibility). No-op for the
        intelligent interviewer; context lives in ``memory``."""
        if ctx:
            self.memory["dataset_context"] = ctx

    def ingest_chat(self, text: str) -> tuple[str, bool]:
        """Process a chat line through the LLM conversation (orchestrator
        compatibility). Returns (reply, advanced)."""
        response = self.chat(text)
        # advanced=True when the interview is complete and confirmed
        advanced = self.state.confirmed and self.state.is_complete()
        return response, advanced

    def parse_action(self, text: str, requirements: Requirements) -> dict[str, Any] | None:
        """Parse a tool-like instruction into a validated action dict
        (orchestrator compatibility). Returns None for ordinary chat text."""
        return None

    def reset(self, defaults: Requirements | None = None) -> None:
        """Reset conversation state.

        Args:
            defaults: Optional Requirements to pre-populate the conversation state,
                matching the signature of ``InterviewerAgent.reset()`` so the
                orchestrator can call it uniformly regardless of interviewer type.
        """
        self.state = ConversationState()
        self.conversation_history = []
        if defaults is None:
            return
        # Populate conversation state from the restored Requirements so a
        # project-scoped resume carries forward the user's saved settings.
        self.state.goal = defaults.goal or None
        self.state.task_type = defaults.task_type or None
        self.state.metric = defaults.metric or None
        self.state.target_value = defaults.target_value or None
        self.state.target_column = defaults.target_column or None
        self.state.data_source = defaults.dataset_source or None
        self.state.max_rows = defaults.max_rows or None
        self.state.confirmed = bool(defaults.confirm)
