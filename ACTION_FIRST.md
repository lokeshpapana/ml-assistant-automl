# Action-first prototype (28 Dec 2026)

The chat can now execute clear local ML tasks instead of only discussing them. The shortcut is deterministic: it performs real Python training and prediction without making an LLM request. General conversation and larger research/planning requests still use the existing configured provider.

## Use it

For an isolated synthetic demo, double-click **Run-ActionFirst-Demo.cmd**. It starts a loopback server on port 8765 using a new temporary SQLite database and the project interpreter. It won't load existing projects or upload folders. Open http://127.0.0.1:8765/static/workspace.html, create a project, open Chat and click **Run local demo**. Press Ctrl+C in its console to stop. No server is started automatically by installing the prototype.

For your existing project data, from the repository directory in PowerShell:

    $env:DEBUG='false'
    .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000/static/workspace.html, select/create a project, and open its Chat tab. If the previous server is still running, restart it before opening the prototype so it loads the new code. The local server is not authenticated; do not expose it publicly.

| What to do | Action |
|---|---|
| One-click proof | Click **Run local demo** (or type "Run the synthetic classification demo"). It creates a reproducible 280-row synthetic dataset, validates it, trains and compares three classifiers, refits the winner on training+validation, measures held-out metrics, saves the artifact and executes a sample prediction. |
| Real project data | Click **Attach dataset**, select a CSV, then type "Train my uploaded dataset to predict demand using MAE" (replace demand with the actual target column). It validates the data and executes immediately. |
| More than one possible dataset or target | Click the suggested choice or reply with its name/number. No need to repeat the whole request. |
| Structured saved model prediction | Type 'Predict with saved model: {"temperature": 26, "load": 0.8}' with the model's actual input column names. This works automatically when exactly one completed saved model exists in this session. After a run, click **Draft prediction**, replace the placeholders, and send. It binds to the exact completed run. With multiple saved models, the generic command lists choices rather than guessing. You can also explicitly type `Predict with run <run ID>: <JSON>` or `Predict with model <artifact ID>: <JSON>`. No model is retrained. |
| Progress and evidence | Watch phase updates in chat; use the returned run/compare links, Predictions, or "Workflow status". |

The local shortcut is for supervised single-label classification and regression with random (stratified for classification) splits and ordinary tabular features. It checks appropriate targets, excludes obvious identifier/exact target-copy inputs, rejects unsuitable classes/cleaned splits and warns about repeated entities/common time columns. This is **not** proof against all semantic leakage. Special feature/model constraints, group/time splits, multilabel, and public-data research remain in the existing provider-based workflow. Invalid or ambiguous data never creates a phantom completed experiment. Synthetic metrics do not establish performance on real-world tasks.

No new cloud/billing account or API key is needed for this bounded workflow; no external research is performed by it. The existing app separately supports Cloudflare/Groq/Ollama for general chat, and its chart page can request the Chart.js CDN.

## Verify (isolated test data)

    .\.venv\Scripts\python.exe -m pytest -q -s tests/test_action_first.py

This exercises the real WebSocket and REST chat entry points with synthetic data. It verifies persisted run, held-out metrics, downloadable model, actual predictions, one-answer clarification, and negative cases. For an optional real browser click with installed Playwright and Edge:

    py -3.11 scripts/smoke_action_ui.py

The browser smoke launches its own loopback server and disposable database, blocks external browser requests, clicks the actual chat button, verifies completion/model receipt, and reloads chat history. Neither test uses the developer database or uploads.

## Verification evidence (28 Dec 2026)

- Real Edge browser UI, temporary localhost server, external browser traffic blocked: one click completed training/prediction in 1.953 s; the receipt remained after reloading; zero page errors.
- Demo (280 synthetic rows, three validation model trials, 56 held-out rows): macro F1 0.946411; accuracy 0.946429; sample prediction came from the same exact persisted run artifact.
- Uploaded synthetic regression test (160 rows, two trials): held-out MAE 0.084379; R2 0.999977; persisted saved-model prediction 31.493934.
- Existing focused regression suite + action test: **48 passed**, including MCP roundtrip, one-answer target/dataset clarification, duplicate concurrent request handling, direct cross-project rejection, and incorrect prediction inputs. These are local fixture results, not performance claims for your data.
- Project environment repair: original .venv/pyvenv.cfg redirected to a missing Windows Store Python installation. Its original contents are backed up as .venv/pyvenv.cfg.before-action-first. Only the stale base home/executable pointer was changed to the installed Python 3.11.9 (same version); no global packages changed. The project interpreter and local MCP gateway were verified.
