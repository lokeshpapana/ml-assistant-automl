"""Intelligent AutoML Orchestrator - AI-driven instead of rule-based.

This orchestrator uses real AI reasoning to:
- Understand what the user wants
- Analyze results and explain them
- Adapt strategy based on what's working
- Have natural conversations during training

Uses the configured free-tier provider or deterministic rules; choose an account/model
that remains within its current free allocation.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from backend.agents.free_intelligent_agent import FreeIntelligentAgent
from backend.central_store import get_central_store
from backend.config import settings
from backend.mlflow_tracker import get_tracker
from backend.orchestrator import AutoMLOrchestrator
from backend.ws_bus import get_event_bus


class IntelligentAutoMLOrchestrator(AutoMLOrchestrator):
    """AI-powered orchestrator with provider-assisted reasoning and rule fallback."""

    def __init__(self):
        super().__init__()
        # The legacy use_ollama flag enables the shared configured provider.
        self.ai_agent = FreeIntelligentAgent(role="ml_advisor", use_ollama=True)
        self.adaptive_mode = True  # AI chooses models instead of fixed ladder

    def start(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
        """Start with AI understanding of the goal."""
        with self._lock:
            if self.state in ("TRAINING", "DATA_FETCH", "RESEARCH"):
                return {"status": "busy", "state": self.state}

            incoming = config or {}

            # If user provided natural language goal, use AI to understand it
            if incoming.get("goal") and not incoming.get("metric"):
                self._emit({
                    "type": "agent_message",
                    "agent": "ai_advisor",
                    "text": "Let me understand what you want to achieve...",
                    "reasoning": "Using AI to analyze your goal and create a strategy"
                })

                project_context = {
                    "goal": incoming.get("goal"),
                    "dataset_available": self.store.shape()[0] > 0 if self.store else False,
                    "previous_runs": []  # TODO: Add from runlog
                }

                understanding = self.ai_agent.understand_assignment(
                    user_input=incoming["goal"],
                    project_context=project_context
                )

                # Update config with AI's understanding
                if understanding.get("target_column"):
                    incoming["target_column"] = understanding["target_column"]
                if understanding.get("success_metric"):
                    incoming["metric"] = understanding["success_metric"]
                if understanding.get("target_value"):
                    incoming["metric"] = f"{understanding['success_metric']} >= {understanding['target_value']}"

                # Share AI's understanding with user
                self._emit({
                    "type": "agent_message",
                    "agent": "ai_advisor",
                    "text": f"**Here's what I understand:**\n\n"
                            f"**Objective:** {understanding.get('objective')}\n"
                            f"**Strategy:** {understanding.get('strategy')}\n\n"
                            f"**My reasoning:** {understanding.get('reasoning')}",
                    "reasoning": "AI analysis of your goal",
                    "context": understanding
                })

                # If AI has questions, ask them
                if understanding.get("questions"):
                    self._emit({
                        "type": "agent_message",
                        "agent": "ai_advisor",
                        "text": f"Before I start, I have some questions:\n" +
                                "\n".join([f"• {q}" for q in understanding["questions"]]),
                        "reasoning": "Need clarification to proceed optimally"
                    })
                    return {
                        "status": "needs_clarification",
                        "understanding": understanding
                    }

        # Continue with standard start
        return super().start(incoming)

    def _run_loop(self) -> None:
        """AI-enhanced training loop that adapts based on results."""
        try:
            # Standard data fetch
            self._set_state("DATA_FETCH")
            summary = self.data_fetcher.fetch(self.requirements, self._emit)

            # Initialize trainer
            from backend.agents.common import parse_target_spec
            req = self.requirements
            target_spec = parse_target_spec({
                "metric": req.metric,
                "value": req.target_value,
                "direction": req.direction
            })

            from backend.agents.trainer import TrainerAgent
            self.trainer = TrainerAgent(
                task_type=req.task_type,
                test_size=settings.automl_test_size,
                target_column=req.target_column
            )

            iteration = 0
            consecutive_no_improvement = 0

            while iteration < req.max_iterations:
                if self.stop_event.is_set():
                    break

                self._set_state("TRAINING")

                # AI decides which model to try next (instead of fixed ladder)
                if self.adaptive_mode and iteration > 0:
                    available_models = [c["model"] for c in self.trainer.ladder]
                    suggestion = self.ai_agent.suggest_next_model(
                        iterations=self.iterations,
                        available_models=available_models,
                        target_spec=target_spec.to_dict()
                    )

                    # Reorder ladder based on AI suggestion
                    recommended = suggestion.get("recommended_model")
                    if recommended:
                        self._emit({
                            "type": "agent_message",
                            "agent": "ai_advisor",
                            "text": f"I recommend trying **{recommended}** next.",
                            "reasoning": suggestion.get("reasoning", "AI-based model selection"),
                            "context": suggestion
                        })

                        # Move recommended model to front of ladder
                        for i, candidate in enumerate(self.trainer.ladder):
                            if recommended in candidate["model"]:
                                self.trainer.ladder = [candidate] + self.trainer.ladder[:i] + self.trainer.ladder[i+1:]
                                break

                # Train iteration
                record = self.trainer.train_iteration(
                    self.store,
                    target_spec,
                    iteration,
                    self._emit,
                    time_budget=settings.automl_model_time_budget
                )
                self.iterations.append(record)

                # AI analyzes the result
                if iteration > 0 and iteration % 3 == 0:  # Every 3 iterations
                    analysis = self.ai_agent.analyze_results(
                        iterations=self.iterations,
                        best_model=self.best if self.best else self.trainer.best,
                        target_spec=target_spec.to_dict()
                    )

                    self._emit({
                        "type": "agent_message",
                        "agent": "ai_advisor",
                        "text": f"**Progress Analysis:**\n\n{analysis.get('summary')}\n\n"
                                f"**Recommendations:**\n" +
                                "\n".join([f"• {r}" for r in analysis.get('recommendations', [])]),
                        "reasoning": "AI analysis of experiment progress",
                        "context": {"full_analysis": analysis.get("analysis")}
                    })

                # Check if target met
                if record["target_met"]:
                    self._set_state("DONE")

                    # AI explains the success
                    final_analysis = self.ai_agent.analyze_results(
                        iterations=self.iterations,
                        best_model=record,
                        target_spec=target_spec.to_dict()
                    )

                    self._emit({
                        "type": "agent_message",
                        "agent": "ai_advisor",
                        "text": f"🎉 **Target achieved!**\n\n{final_analysis.get('analysis')}",
                        "reasoning": "AI analysis of successful completion",
                        "context": final_analysis
                    })
                    break

                # Track improvement
                if iteration > 0:
                    prev_metric = self.iterations[-2]["target_metric"]
                    curr_metric = record["target_metric"]
                    if curr_metric <= prev_metric:
                        consecutive_no_improvement += 1
                    else:
                        consecutive_no_improvement = 0

                # AI suggests feature engineering if stuck
                if consecutive_no_improvement >= 3:
                    dataset_info = {
                        "rows": self.store.shape()[0],
                        "columns": self.store.columns()
                    }
                    fe_suggestions = self.ai_agent.suggest_feature_engineering(
                        dataset_info=dataset_info,
                        current_performance=record["target_metric"],
                        target_performance=target_spec.value
                    )

                    if fe_suggestions.get("suggestions"):
                        self._emit({
                            "type": "agent_message",
                            "agent": "ai_advisor",
                            "text": f"**Progress has plateaued. I suggest feature engineering:**\n\n" +
                                    "\n".join([f"• **{s['name']}**: {s.get('reasoning', '')}"
                                             for s in fe_suggestions["suggestions"][:3]]),
                            "reasoning": "AI-suggested feature engineering to break through plateau",
                            "context": fe_suggestions
                        })

                    consecutive_no_improvement = 0  # Reset after suggestion

                iteration += 1

            if self.stop_event.is_set():
                self._set_state("PAUSED")
            elif self.state == "TRAINING":
                self._set_state("DONE")

                # Final AI analysis
                final_analysis = self.ai_agent.analyze_results(
                    iterations=self.iterations,
                    best_model=self.trainer.best if self.trainer else None,
                    target_spec=target_spec.to_dict()
                )

                self._emit({
                    "type": "agent_message",
                    "agent": "ai_advisor",
                    "text": f"**Training Complete**\n\n{final_analysis.get('analysis')}",
                    "reasoning": "AI analysis of final results",
                    "context": final_analysis
                })

            self._finalize()
            self._evaluate_project_after_run()

        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self._set_state("FAILED")
            self._emit({
                "type": "agent_message",
                "agent": "ai_advisor",
                "text": f"I encountered an error: {self.error}",
                "reasoning": "Exception during training"
            })

        finally:
            self.finished_at = time.strftime("%Y-%m-%dT%H:%M:%S")

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any]:
        """Enhanced message handling with AI conversation."""
        event = message.get("event") or message.get("type")

        if event == "chat":
            text = message.get("message") or message.get("content") or ""
            pid = message.get("project_id") or self.project_id
            sid = message.get("session_id") or self.session_id

            # During training, use AI to answer questions
            if self.state in ("TRAINING", "RESEARCH", "DATA_FETCH"):
                if text.strip().lower() in {"stop", "stop training", "halt", "pause"}:
                    self.request_stop("chat-command")
                    return {"status": "stop_signal_sent"}

                # AI answers the question using current context
                context = {
                    "state": self.state,
                    "iterations_completed": len(self.iterations),
                    "best_metric": self.trainer.best.get("target_metric") if self.trainer and self.trainer.best else None,
                    "current_model": self.iterations[-1].get("model") if self.iterations else None,
                    "target": f"{self.requirements.metric} {self.requirements.direction} {self.requirements.target_value}"
                }

                answer = self.ai_agent.answer_question(
                    question=text,
                    context=context
                )

                self._agent_reply(
                    answer,
                    pid,
                    sid,
                    agent="ai_advisor",
                    reasoning="AI-generated response based on current experiment state",
                    context=context
                )
                return {"status": "ok"}

        # Fall back to parent implementation
        return super().handle_message(message)
