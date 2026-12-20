import asyncio

from backend.agents.website_agent import WebsiteAgent, _SYSTEM_PROMPT, _looks_like_tool_call


def test_unparsed_and_malformed_tool_payloads_are_detected():
    assert _looks_like_tool_call('{"name":"api_4","parameters":{"path":"project"}')
    assert _looks_like_tool_call('```json\n{"operation_id":"get_project","arguments": {\n```')
    assert not _looks_like_tool_call('{"name":"Ada","city":"London"}')
    assert not _looks_like_tool_call("The project is ready to review.")


def test_confirmation_summary_is_plain_language_without_api_payloads():
    operation = {"method": "POST", "path": "/ml/experiments/{experiment_id}/run"}
    answer = WebsiteAgent._confirmation_explanation(
        operation,
        {"target_column": "emotion", "task_type": "classification", "models": ["logistic regression"], "test_size": 0.2},
        {"async_mode": "False"},
    )
    assert "training run" in answer
    assert "target emotion" in answer
    assert "models logistic regression" in answer
    assert "test split 20%" in answer
    assert "{" not in answer
    assert "/ml/experiments/" not in answer
    assert "async_mode" not in answer
    assert WebsiteAgent._confirmation_action(operation, "Run experiment") == "start a model training run"


def test_word_limit_keeps_complete_sentences():
    answer = WebsiteAgent._limit_words(
        "The first sentence is complete. The second sentence adds more unnecessary detail than we need.",
        6,
    )
    assert answer == "The first sentence is complete."
    assert not answer.endswith("...")
    assert WebsiteAgent._clean_answer("Done. 9. You have 12,000 rows.") == "Done. You have 12,000 rows."


def test_advice_and_how_to_questions_do_not_expose_mutating_operations():
    operations = {
        "start_automl_run": {"method": "POST", "path": "/automl/start", "summary": "Start AutoML"},
        "approve_project_brief": {
            "method": "POST",
            "path": "/projects/{project_id}/brief/approve",
            "summary": "Approve project brief",
        },
        "stage_dataset": {
            "method": "POST",
            "path": "/datasets/{dataset_id}/stage",
            "summary": "Stage dataset",
        },
    }

    assert not WebsiteAgent._select_operations(
        "Suggest two baseline models without starting a run.", operations
    )
    assert not WebsiteAgent._select_operations(
        "What should we do next before training?", operations
    )
    assert not WebsiteAgent._select_operations("How do I attach a file?", operations)
    assert not WebsiteAgent._select_operations("What settings are missing before a run?", operations)
    assert "start_automl_run" in WebsiteAgent._select_operations(
        "Start the run now.", operations
    )


def test_prompt_does_not_infer_a_new_upload_or_missing_settings():
    assert "Asking how to attach or upload a file is not evidence" in _SYSTEM_PROMPT
    assert "report only gaps supported by the saved project context" in _SYSTEM_PROMPT
    assert "stratification preserves label proportions but does not prevent leakage by itself" in _SYSTEM_PROMPT


def test_empty_result_fallback_explains_that_there_were_no_matches():
    answer = WebsiteAgent._fallback_action_summary(
        [
            {
                "summary": "List datasets",
                "result": {"status_code": 200, "data": {"items": [], "total": 0}},
            }
        ]
    )
    assert answer == "I checked list datasets, but found no matching records in this project."


def test_cancellation_reply_names_the_pending_action():
    agent = WebsiteAgent(llm=object())
    agent._operations = lambda: {
        "delete_dataset": {"method": "DELETE", "path": "/datasets/{dataset_id}", "summary": "Delete dataset"}
    }
    agent._pending["session"] = {
        "operation_id": "delete_dataset",
        "path_params": {"dataset_id": "synthetic-id"},
        "query": {},
        "body": None,
    }

    answer = asyncio.run(
        agent.respond("Cancel the delete.", project_id="project", session_id="session")
    )
    assert answer == "Cancelled. I did not delete the selected dataset."


def test_fallback_progress_explains_the_daily_free_quota():
    class _LLM:
        def consume_provider_change(self):
            return {
                "from": "cloudflare",
                "to": "ollama",
                "reason": "daily free AI allowance exhausted",
            }

    agent = WebsiteAgent(llm=_LLM())
    progress = []

    async def record(message):
        progress.append(message)

    asyncio.run(agent._report_provider_change(record))

    assert progress == ["Cloudflare reached its daily free AI allowance; using ollama fallback."]
