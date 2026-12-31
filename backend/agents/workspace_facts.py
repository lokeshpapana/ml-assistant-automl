"""Read-only answers grounded in the selected session and persisted experiment."""
import re
from uuid import UUID

from sqlalchemy import select

from backend.database.models import Dataset, Experiment, Project, Run, Session
from backend.workflow_runs import workflow_run_id
from ml.dataset_acquisition.disclosures import dataset_disclosure


def _dataset_answer(data, rows, classes, proposed):
    info = dataset_disclosure(data)
    text = [f"**{'Proposed' if proposed else 'Saved'} dataset** · {info['name']}"]
    if rows:
        text.append(f"- {rows:,} rows in the workspace sample.")
    if info.get("limitations"):
        text.append("- " + info["limitations"])
    elif classes:
        text.append("- Recorded labels include " + ", ".join(map(str, classes)) + ".")
    else:
        text.append("- Label names are unavailable in the saved metadata.")
    text.append("- License information — " + (info.get("license") or "not recorded") + ".")
    url = info.get("license_url") or info.get("url")
    if url:
        text.append(f"[Dataset source]({url})")
    return "\n".join(text)


async def answer_followup(message, project_id, session_id):
    """Prefer the unregistered proposal over a project listing. Never start work here."""
    from backend.database import async_session_maker

    text = " ".join(message.lower().split())
    # Treat short requests for a project overview as reads, even with filler
    # words or a typo in the article. Never send the chat log to summarize it.
    overview = re.fullmatch(
        r"(?:(?:hi|hey|hello|please|can you|could you|would you)[,!. ]+)*"
        r"(?:explain|describe|summari[sz]e|tell me about|what(?:'s| is)|give me (?:a|an) (?:summary|overview) of)"
        r"(?: (?:to me|me|the|th e|this|my|our|current|about))* project"
        r"(?: (?:about|doing|in simple terms|briefly|please|to me))*[?!. ]*"
        r"|(?:project (?:overview|summary|status))\??", text)
    run_question = (re.search(r"\b(?:runs?|experiments?|compare|held.out)\b", text)
                    and re.search(r"\b(?:reconcile|empty|missing|where|saved|stored|reported|metrics|scores?)\b", text))
    data_question = re.search(r"\b(?:neutral|labels?|classes|splits?|licen[cs]\w*|rows?|row counts?|how many examples)\b", text)
    if not (overview or run_question or data_question):
        return None
    if not overview and not re.search(r"\?|^(?:what|which|show|tell|describe|how|does|is|are|where|list|explain|check|before|why)\b|reconcile", text):
        return None
    if re.search(r"\b(?:define|meaning of|what is (?:a|an)|how (?:do|can|should) (?:i|we))\b", text):
        return None
    request = re.split(r"\b(?:please )?(?:do not|don['’]t)\b", text, maxsplit=1)[0]
    if re.search(r"\b(?:build|train (?:a|the|my)|create|develop|download|find (?:a|new)|search for|predict|classify|delete|change|update)\b", request):
        return None
    try:
        pid, sid = UUID(str(project_id)), UUID(str(session_id))
    except ValueError:
        return None
    async with async_session_maker() as db:
        session = await db.get(Session, sid)
        if not session or session.project_id != pid:
            return None
        state = (session.metadata_ or {}).get("ml_workflow") or {}
        query = select(Experiment).where(Experiment.project_id == pid, Experiment.session_id == sid)
        if state.get("experiment_id"):
            try:
                query = query.where(Experiment.id == UUID(str(state["experiment_id"])))
            except ValueError:
                pass  # Legacy session metadata; still scope by project and session.
        exp = await db.scalar(query.order_by(Experiment.created_at.desc()).limit(1))
        intro = []
        if overview:
            project = await db.get(Project, pid)
            if not project:
                return None
            if not exp and not state:
                exp = await db.scalar(select(Experiment).where(Experiment.project_id == pid)
                                      .order_by(Experiment.created_at.desc()).limit(1))
            config = (exp.config or {}) if exp else {}
            plan = config.get("plan") or state.get("plan") or {}
            intro.append(f"**{project.name}**")
            objective = plan.get("objective") or project.description
            if objective:
                intro.append(str(objective)[:600])
            if not exp:
                if state:
                    intro.append(f"Workflow status **{state.get('status', 'unknown').replace('_', ' ')}**.")
                else:
                    intro.append("No experiment has been recorded. Describe the prediction goal or use **Research and train** to start.")
                return "\n\n".join(intro)
            dataset = await db.get(Dataset, exp.dataset_id)
            if dataset and dataset.project_id == pid:
                info = dataset_disclosure({"name": dataset.name})
                intro.append(f"Dataset **{dataset.name}**" + (f" · {dataset.rows:,} rows" if dataset.rows else ""))
                if info.get("limitations"):
                    intro.append(info["limitations"] + " " + info["license"] + ".")
        if (overview or run_question) and exp and not (data_question and state.get("status") == "awaiting_approval"):
            if "plan" not in (exp.config or {}) or "experiment" not in exp.config:
                if overview:
                    return "\n\n".join(intro + [f"Experiment **{exp.name}** is {exp.status.value}."])
                return None
            record = await db.get(Run, workflow_run_id(exp.id))
            final = (exp.metrics or {}).get("final") or {}
            answer = intro + [f"Experiment **{exp.name}** is **{exp.status.value}**."]
            if record and record.project_id == pid and (record.config or {}).get("experiment_id") == str(exp.id):
                answer.append(f"[Open run {record.id}](#/projects/{pid}/runs/{record.id}) · "
                              f"[Compare trials](#/projects/{pid}/compare/{record.id})")
            else:
                answer.append("The experiment has no linked run record. Open Experiments to check for recoverable records.")
            if final.get("metrics"):
                answer.append(f"Recorded held-out metrics for **{final.get('model') or 'the selected model'}**")
                answer.extend(f"- {key} {value:.4f}" for key, value in final["metrics"].items()
                              if isinstance(value, (int, float)))
            return "\n".join(answer)
        if run_question and not exp and not data_question:
            return "I found no experiment recorded in this session. Open Experiments to check other sessions in the project."
        if not data_question:
            return None
        data = state.get("dataset") or {}
        proposed = state.get("status") == "awaiting_approval"
        rows = state.get("rows")
        if not proposed:
            dataset = await db.get(Dataset, exp.dataset_id) if exp else None
            if not dataset and not data:
                choices = (await db.scalars(select(Dataset).where(
                    Dataset.project_id == pid, Dataset.session_id == sid).limit(2))).all()
                dataset = choices[0] if len(choices) == 1 else None
            if dataset and dataset.project_id == pid:
                source = (dataset.profile or {}).get("source")
                data = {**(source if isinstance(source, dict) else {}), **data, "name": dataset.name}
                rows = dataset.rows
        if not data.get("name"):
            return None
        named = re.findall(r"[\w.-]+/[\w.-]+", text)
        if named and data["name"].lower() not in named:
            return None
        return _dataset_answer(data, rows, state.get("classes"), proposed)
