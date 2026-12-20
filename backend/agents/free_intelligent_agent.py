"""Intelligent AutoML advisor using the shared free-tier/local LLM provider.

Deterministic rule-based behavior remains available when no LLM provider is configured.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.agents.llm import BaseLLM, get_llm


class AssignmentExtraction(BaseModel):
    objective: str = Field(min_length=1, max_length=500)
    task_type: Literal["classification", "regression", "auto"]
    success_metric: str = Field(min_length=1, max_length=30)
    target_value: float = Field(gt=0, le=1)
    strategy: str = Field(max_length=800)
    reasoning: str = Field(max_length=600)
    warnings: list[str] = Field(default_factory=list, max_length=6)
    questions: list[str] = Field(default_factory=list, max_length=4)


class ResultAnalysis(BaseModel):
    summary: str = Field(min_length=1, max_length=300)
    observations: list[str] = Field(default_factory=list, max_length=5)
    recommendations: list[str] = Field(default_factory=list, max_length=5)

class FreeIntelligentAgent:
    """Intelligent advisor using shared provider calls or deterministic heuristics."""

    def __init__(
        self,
        role: str = "ml_advisor",
        use_ollama: bool = True,
        llm: BaseLLM | None = None,
    ):
        """Initialize the free intelligent agent.

        Args:
            role: The agent's specialty
            use_ollama: Backward-compatible toggle for provider-assisted responses.
        """
        self.role = role
        self.conversation_history: list[dict[str, str]] = []
        self.context: dict[str, Any] = {}
        self.llm = (llm or get_llm()) if use_ollama else None
        self.use_llm = bool(use_ollama and self.llm and getattr(self.llm, "name", "local") != "local")
        # Keep the old attribute for callers that inspect it; it now means that
        # provider-assisted responses are enabled, not that Ollama is selected.
        self.use_ollama = self.use_llm

    def _llm_chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.5) -> str | None:
        """Use only the configured shared provider; never call a vendor from this agent."""
        if not self.use_llm or self.llm is None:
            return None
        try:
            response = self.llm.chat(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=400,
                timeout=15,
            )
            if getattr(self.llm, "name", "") == "local":
                return None
            return str(response or "").strip() or None
        except Exception:  # noqa: BLE001 - rules remain the deterministic fallback
            return None

    def understand_assignment(self, user_input: str, project_context: dict[str, Any]) -> dict[str, Any]:
        """Understand goals with the configured provider or deterministic rules."""

        # Try the configured provider first.
        if self.use_llm and self.llm is not None:
            system_prompt = "You are an ML expert. Extract: objective, task_type, success_metric, target_value, strategy. Return JSON only."
            user_prompt = f"User request: {user_input}\n\nExtract ML details as JSON with keys: objective, task_type, success_metric, target_value, strategy, reasoning"
            try:
                extracted = self.llm.chat_json(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    AssignmentExtraction,
                    temperature=0.3,
                    max_tokens=400,
                    timeout=15,
                )
                if getattr(self.llm, "name", "") != "local":
                    return extracted.model_dump()
            except Exception:  # noqa: BLE001 - invalid model JSON falls through to rules
                pass

        # Fallback: FREE rule-based understanding (works offline!)
        understanding = self._rule_based_understanding(user_input, project_context)
        return understanding

    def _rule_based_understanding(self, user_input: str, project_context: dict[str, Any]) -> dict[str, Any]:
        """FREE rule-based goal understanding - no LLM needed!"""
        lowered = user_input.lower()

        # Detect task type
        if any(word in lowered for word in ["predict", "classify", "category", "spam", "churn", "fraud"]):
            task_type = "classification"
        elif any(word in lowered for word in ["forecast", "price", "sales", "revenue", "value", "amount"]):
            task_type = "regression"
        else:
            task_type = "classification"  # Default

        # Extract metric
        metric_map = {
            "accuracy": ["accuracy", "acc"],
            "f1": ["f1", "f-score", "f1-score"],
            "precision": ["precision", "prec"],
            "recall": ["recall", "sensitivity"],
            "roc_auc": ["auc", "roc", "auroc"],
            "r2": ["r2", "r²", "r-squared"],
            "rmse": ["rmse", "root mean"],
            "mae": ["mae", "mean absolute"]
        }

        success_metric = "f1" if task_type == "classification" else "r2"
        for metric, keywords in metric_map.items():
            if any(kw in lowered for kw in keywords):
                success_metric = metric
                break

        # Extract target value
        target_value = 0.85  # Default
        numbers = re.findall(r'(\d+(?:\.\d+)?)\s*%?', user_input)
        for num_str in numbers:
            num = float(num_str)
            if 0 < num <= 1:  # Already a decimal
                target_value = num
                break
            elif 1 < num <= 100:  # Percentage
                target_value = num / 100
                break

        # Build strategy
        if task_type == "classification":
            strategy = (
                "I'll start with tree-based models (Random Forest, XGBoost) as they handle mixed features well "
                f"and provide interpretability. Using {success_metric} metric which is appropriate for classification. "
                "Will iterate through model complexity: baseline → ensemble → tuned models."
            )
            reasoning = (
                f"{success_metric.upper()} is a good metric for classification as it balances precision and recall. "
                "Tree models are robust to outliers and don't require feature scaling."
            )
        else:
            strategy = (
                "I'll start with Linear Regression as a baseline, then move to tree ensembles (Random Forest, XGBoost) "
                f"which typically excel at regression tasks. Using {success_metric} to measure fit quality."
            )
            reasoning = (
                f"{success_metric.upper()} measures how well the model explains variance. "
                "Starting simple (linear) helps identify if relationships are linear or need complex models."
            )

        return {
            "objective": user_input,
            "task_type": task_type,
            "success_metric": success_metric,
            "target_value": target_value,
            "strategy": strategy,
            "reasoning": reasoning,
            "warnings": self._generate_warnings(task_type, project_context),
            "questions": []
        }

    def _generate_warnings(self, task_type: str, context: dict[str, Any]) -> list[str]:
        """Generate smart warnings based on context."""
        warnings = []

        if task_type == "classification":
            warnings.append("Check for class imbalance - may need SMOTE or class weights")

        rows = context.get("rows", 0)
        if rows < 1000:
            warnings.append("Small dataset (<1000 rows) - watch for overfitting")
        elif rows > 100000:
            warnings.append("Large dataset (>100k rows) - training may take time")

        return warnings

    def analyze_results(
        self,
        iterations: list[dict[str, Any]],
        best_model: dict[str, Any] | None,
        target_spec: dict[str, Any]
    ) -> dict[str, str]:
        """Analyze results with the configured provider or deterministic rules."""

        # Try the configured provider first.
        if self.use_llm and self.llm is not None and len(iterations) > 0:
            summary = self._format_iterations_for_llm(iterations, best_model, target_spec)
            system_prompt = (
                "Analyze only the supplied experiment records. Use no new metrics, model results, "
                "or dataset facts. If evidence is insufficient, say so. Return concise observations "
                "and recommendations as the requested JSON schema."
            )
            try:
                result = self.llm.chat_json(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": summary},
                    ],
                    ResultAnalysis,
                    temperature=0.2,
                    max_tokens=400,
                    timeout=15,
                )
                if getattr(self.llm, "name", "") != "local":
                    analysis = "\n".join([result.summary, *result.observations]).strip()
                    if self._has_unverified_numbers(analysis + " " + " ".join(result.recommendations), iterations, target_spec):
                        raise ValueError("analysis included a number not present in the run evidence")
                    return {
                        "analysis": analysis,
                        "summary": result.summary,
                        "recommendations": result.recommendations,
                    }
            except Exception:  # noqa: BLE001 - deterministic analysis remains authoritative
                pass

        # Fallback: FREE rule-based analysis
        return self._rule_based_analysis(iterations, best_model, target_spec)

    def _rule_based_analysis(
        self,
        iterations: list[dict[str, Any]],
        best_model: dict[str, Any] | None,
        target_spec: dict[str, Any]
    ) -> dict[str, str]:
        """FREE intelligent analysis using pattern recognition."""

        if not iterations:
            return {
                "analysis": "No iterations completed yet.",
                "summary": "Training just started",
                "recommendations": ["Wait for first iteration to complete"]
            }

        # Analyze patterns
        metrics = [it.get("target_metric", 0) for it in iterations]
        models_tried = [it.get("model", "") for it in iterations]

        best_metric = max(metrics) if metrics else 0
        worst_metric = min(metrics) if metrics else 0
        improvement = best_metric - worst_metric if len(metrics) > 1 else 0

        target_met = best_metric >= target_spec.get("value", 0.85)
        gap = target_spec.get("value", 0.85) - best_metric

        # Build analysis
        analysis_parts = []

        # 1. What happened
        if target_met:
            analysis_parts.append(
                f"🎉 **Target achieved!** Best model reached {best_metric:.4f}, "
                f"exceeding the {target_spec.get('value'):.2f} target."
            )
        else:
            analysis_parts.append(
                f"**Progress:** Best metric is {best_metric:.4f}, "
                f"which is {gap:.4f} away from target ({target_spec.get('value'):.2f})."
            )

        # 2. Pattern analysis
        if improvement > 0.05:
            analysis_parts.append(
                f"\n**Strong improvement:** Models improved significantly (+{improvement:.4f}). "
                "Clear upward trend suggests we're on the right track."
            )
        elif improvement > 0.01:
            analysis_parts.append(
                f"\n**Steady progress:** Gradual improvement (+{improvement:.4f}). "
                "Models are learning patterns but gains are slowing."
            )
        else:
            analysis_parts.append(
                "\n**Plateau detected:** Recent models show minimal improvement. "
                "May need different approach (feature engineering or new model family)."
            )

        # 3. Model performance comparison
        tree_models = [m for m in models_tried if any(x in m for x in ["forest", "xgb", "lgb", "gradient"])]
        linear_models = [m for m in models_tried if any(x in m for x in ["linear", "logistic", "ridge"])]

        if tree_models and linear_models:
            tree_avg = sum(it["target_metric"] for it in iterations if it["model"] in tree_models) / len(tree_models)
            linear_avg = sum(it["target_metric"] for it in iterations if it["model"] in linear_models) / len(linear_models)

            if tree_avg > linear_avg + 0.03:
                analysis_parts.append(
                    f"\n**Model insight:** Tree-based models ({tree_avg:.3f}) significantly outperform "
                    f"linear models ({linear_avg:.3f}). Data has complex non-linear patterns."
                )
            elif linear_avg > tree_avg + 0.03:
                analysis_parts.append(
                    f"\n**Model insight:** Linear models ({linear_avg:.3f}) perform better than "
                    f"tree models ({tree_avg:.3f}). Relationships are mostly linear—simpler is better."
                )

        # 4. Recommendations
        recommendations = []
        if gap > 0.05:
            recommendations.append("Try advanced ensemble methods (stacking, boosting)")
            recommendations.append("Consider feature engineering to capture missing patterns")
        elif gap > 0.01:
            recommendations.append("Fine-tune hyperparameters of best model")
            recommendations.append("Try feature interactions between top important features")
        elif target_met:
            recommendations.append("Target achieved! Consider deploying this model")
            recommendations.append("Document feature importance for stakeholders")
        else:
            recommendations.append("Explore feature engineering strategies")
            recommendations.append("Check for data quality issues or outliers")

        analysis_parts.append("\n\n**Recommendations:**\n• " + "\n• ".join(recommendations))

        full_analysis = "".join(analysis_parts)

        return {
            "analysis": full_analysis,
            "summary": analysis_parts[0].replace("**", "").replace("🎉", "").strip(),
            "recommendations": recommendations
        }

    def _format_iterations_for_llm(self, iterations, best_model, target_spec) -> str:
        """Format data for LLM analysis."""
        summary = f"Goal: {target_spec.get('metric')} {target_spec.get('op', '>=')} {target_spec.get('value')}\n\n"
        summary += "Iterations:\n"
        for it in iterations[-5:]:  # Last 5
            summary += f"- {it.get('model')}: {it.get('target_metric'):.4f}\n"
        if best_model:
            summary += f"\nBest: {best_model.get('model')} = {best_model.get('target_metric'):.4f}"
        return summary

    @staticmethod
    def _has_unverified_numbers(
        text: str,
        iterations: list[dict[str, Any]],
        target_spec: dict[str, Any],
    ) -> bool:
        """Reject numeric claims not present in the supplied run evidence."""
        allowed: list[float] = []
        for iteration in iterations:
            for key in ("target_metric", "training_time_seconds"):
                try:
                    allowed.append(float(iteration[key]))
                except (KeyError, TypeError, ValueError):
                    continue
        try:
            allowed.append(float(target_spec.get("value")))
        except (TypeError, ValueError):
            pass
        for raw in re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?\s*%?", text):
            value = float(raw.replace("%", "").strip())
            if raw.strip().endswith("%"):
                value /= 100
            if not any(abs(value - known) <= 0.01 for known in allowed):
                return True
        return False

    def _extract_recommendations_from_text(self, text: str) -> list[str]:
        """Extract action items from text."""
        recommendations = []
        for line in text.split('\n'):
            line = line.strip()
            if line and (line.startswith(('-', '•', '*')) or (line and line[0].isdigit() and '. ' in line)):
                recommendations.append(line.lstrip('-•*0123456789. '))
        return recommendations[:3]

    def suggest_next_model(
        self,
        iterations: list[dict[str, Any]],
        available_models: list[str],
        target_spec: dict[str, Any]
    ) -> dict[str, Any]:
        """Suggest next model using FREE pattern recognition."""

        if not iterations or not available_models:
            return {
                "recommended_model": available_models[0] if available_models else "random_forest",
                "reasoning": "Starting with baseline model",
                "hyperparameters": {}
            }

        # Analyze what's worked so far
        model_performance = {}
        for it in iterations:
            model = it.get("model", "")
            metric = it.get("target_metric", 0)
            if model:
                if model not in model_performance:
                    model_performance[model] = []
                model_performance[model].append(metric)

        # Average performance per model family
        family_performance = {}
        for model, metrics in model_performance.items():
            avg = sum(metrics) / len(metrics)
            family = self._get_model_family(model)
            if family not in family_performance or avg > family_performance[family]:
                family_performance[family] = avg

        # Find best performing family
        best_family = max(family_performance, key=family_performance.get) if family_performance else "tree"

        # Recommend model from best family that hasn't been tried
        tried_models = set(model_performance.keys())
        for model in available_models:
            if model not in tried_models and self._get_model_family(model) == best_family:
                return {
                    "recommended_model": model,
                    "reasoning": f"{best_family} models performing best so far. {model} is similar and untried.",
                    "hyperparameters": self._suggest_hyperparameters(model, iterations),
                    "expected_improvement": "Should perform similarly or better"
                }

        # All tried, suggest tuned version of best
        best_model = max(model_performance, key=lambda m: max(model_performance[m]))
        return {
            "recommended_model": best_model,
            "reasoning": f"{best_model} performed best previously. Trying with tuned hyperparameters.",
            "hyperparameters": self._suggest_hyperparameters(best_model, iterations),
            "expected_improvement": "Hyperparameter tuning may improve performance"
        }

    def _get_model_family(self, model: str) -> str:
        """Classify model into family."""
        if any(x in model for x in ["forest", "tree"]):
            return "tree"
        if any(x in model for x in ["xgb", "lgb", "gradient", "boost"]):
            return "boosting"
        if any(x in model for x in ["linear", "logistic", "ridge", "lasso"]):
            return "linear"
        if "neural" in model or "mlp" in model:
            return "neural"
        return "other"

    def _suggest_hyperparameters(self, model: str, iterations: list[dict[str, Any]]) -> dict[str, Any]:
        """Suggest hyperparameters based on model type."""
        # Smart defaults based on model and iteration count
        iteration_count = len(iterations)

        if "xgb" in model:
            return {
                "n_estimators": 300 + (iteration_count * 50),
                "learning_rate": 0.05 / (1 + iteration_count * 0.1),
                "max_depth": 5 + min(iteration_count, 2)
            }
        elif "lightgbm" in model or "lgb" in model:
            return {
                "n_estimators": 300 + (iteration_count * 50),
                "learning_rate": 0.03 / (1 + iteration_count * 0.1),
                "num_leaves": 63 + (iteration_count * 16)
            }
        elif "forest" in model:
            return {
                "n_estimators": 200 + (iteration_count * 50),
                "max_depth": None,
                "min_samples_split": 2
            }
        return {}

    def explain_feature_importance(
        self,
        feature_importance: dict[str, float],
        feature_descriptions: dict[str, str] | None = None
    ) -> str:
        """Explain features using FREE templates with smart content."""

        sorted_features = sorted(
            feature_importance.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:5]  # Top 5

        if not sorted_features:
            return "No feature importance data available yet."

        # Build explanation
        explanation = "**Feature Importance Analysis:**\n\n"
        explanation += "Your model's predictions are primarily driven by:\n\n"

        for i, (feat, score) in enumerate(sorted_features, 1):
            percentage = score * 100
            explanation += f"{i}. **{feat}** ({percentage:.1f}% importance)\n"

            # Add smart insights based on feature name
            if any(x in feat.lower() for x in ["age", "time", "duration", "days"]):
                explanation += "   → Temporal factor - timing matters for this prediction\n"
            elif any(x in feat.lower() for x in ["amount", "price", "cost", "spend", "revenue"]):
                explanation += "   → Financial factor - monetary values are key drivers\n"
            elif any(x in feat.lower() for x in ["count", "frequency", "number"]):
                explanation += "   → Quantity factor - how often/how many influences outcome\n"
            elif "ratio" in feat.lower() or "_x_" in feat.lower():
                explanation += "   → Interaction/ratio - relationship between variables matters\n"
            explanation += "\n"

        explanation += "\n**Practical insight:** Focus on these top features when:\n"
        explanation += "• Collecting new data (prioritize data quality here)\n"
        explanation += "• Explaining predictions to stakeholders\n"
        explanation += "• Engineering new features (create variations of these)"

        return explanation

    def answer_question(self, question: str, context: dict[str, Any]) -> str:
        """Answer questions with the configured provider or deterministic responses."""

        # Try the configured provider first.
        if self.use_llm:
            system_prompt = "You are an ML assistant. Answer questions clearly and helpfully based on context."
            user_prompt = f"Question: {question}\n\nContext: {json.dumps(context, indent=2)}\n\nAnswer briefly and practically."

            llm_response = self._llm_chat(system_prompt, user_prompt, temperature=0.5)
            if llm_response:
                return llm_response

        # Fallback: FREE rule-based Q&A
        return self._rule_based_qa(question, context)

    def _rule_based_qa(self, question: str, context: dict[str, Any]) -> str:
        """FREE intelligent Q&A using pattern matching."""
        lowered = question.lower()

        # Training time questions
        if "slow" in lowered or "long" in lowered or "taking" in lowered:
            model = context.get("current_model", "this model")
            time_sec = context.get("training_time", 0)
            rows = context.get("dataset_rows", 0)

            if time_sec > 60:
                return (
                    f"{model} is taking {time_sec}s because you have {rows:,} rows. "
                    f"This is normal for tree-based models on medium datasets. "
                    f"If speed matters, try LightGBM (often 2-3x faster) or reduce n_estimators."
                )
            else:
                return f"{model} is training in {time_sec}s, which is quite reasonable. No optimization needed."

        # Feature questions
        if "feature" in lowered and ("what" in lowered or "which" in lowered or "show" in lowered):
            n_features = context.get("n_features", 0)
            return (
                f"The dataset has {n_features} features total. "
                f"The model is using all of them (unless some were excluded). "
                f"Would you like me to show feature importance scores?"
            )

        # Progress questions
        if "progress" in lowered or "how close" in lowered or "almost there" in lowered:
            current = context.get("current_metric", 0)
            target = context.get("target_metric", 0.85)
            gap = target - current

            if gap <= 0:
                return f"You've exceeded the target! Current: {current:.4f}, Target: {target:.2f}"
            elif gap < 0.01:
                return f"Very close! Just {gap:.4f} away. Next iteration should reach it."
            elif gap < 0.05:
                return f"Getting there. {gap:.4f} gap remaining - achievable within 2-3 iterations."
            else:
                return f"Gap is {gap:.4f}. Need stronger models or feature engineering."

        # Next steps
        if "next" in lowered or "should i" in lowered or "what now" in lowered:
            current = context.get("current_metric", 0)
            target = context.get("target_metric", 0.85)

            if current >= target:
                return (
                    "Target achieved! Next steps:\n"
                    "1. Document the model and feature importance\n"
                    "2. Test on holdout data to validate\n"
                    "3. Consider deployment or further optimization"
                )
            else:
                return (
                    "To improve further:\n"
                    "1. Try ensemble methods (stacking best models)\n"
                    "2. Add engineered features (ratios, interactions)\n"
                    "3. Tune hyperparameters of top-performing model"
                )

        # Default helpful response
        return (
            f"I can help with that! Based on your experiment:\n"
            f"- Current best: {context.get('current_metric', 'N/A')}\n"
            f"- Target: {context.get('target_metric', 'N/A')}\n"
            f"- Status: {context.get('state', 'training')}\n\n"
            "What specifically would you like to know?"
        )

    def suggest_feature_engineering(
        self,
        dataset_info: dict[str, Any],
        current_performance: float,
        target_performance: float
    ) -> dict[str, Any]:
        """Suggest features using FREE pattern recognition."""

        columns = dataset_info.get("columns", [])
        gap = target_performance - current_performance

        suggestions = []

        # Ratio features (always useful)
        numeric_cols = [c for c in columns if not any(x in c.lower() for x in ["id", "name", "code"])]
        if len(numeric_cols) >= 2:
            suggestions.append({
                "name": f"{numeric_cols[0]}_div_{numeric_cols[1]}",
                "operation": "ratio",
                "columns": numeric_cols[:2],
                "reasoning": "Ratios capture relative relationships better than absolute values"
            })

        # Interaction features
        if len(numeric_cols) >= 2:
            suggestions.append({
                "name": f"{numeric_cols[0]}_x_{numeric_cols[1]}",
                "operation": "interaction",
                "columns": numeric_cols[:2],
                "reasoning": "Interaction terms capture combined effects of features"
            })

        # Binning for high-cardinality numerics
        if any("age" in c.lower() or "time" in c.lower() for c in columns):
            age_col = next((c for c in columns if "age" in c.lower() or "time" in c.lower()), None)
            if age_col:
                suggestions.append({
                    "name": f"{age_col}_bin",
                    "operation": "binning",
                    "columns": [age_col],
                    "reasoning": "Binning captures non-linear patterns in age/time features"
                })

        return {
            "suggestions": suggestions[:3],  # Top 3
            "count": len(suggestions[:3]),
            "reasoning": f"Gap of {gap:.4f} suggests engineered features could help close it"
        }
