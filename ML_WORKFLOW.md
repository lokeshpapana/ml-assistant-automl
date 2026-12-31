# Research and experiment workflow

In a project chat, ask the workspace agent to find data and train or evaluate a model. For example, “Find a public English text emotion dataset with at least nine classes and optimize macro F1.” You can also ask it to use only an existing project dataset.

## What happens

1. The agent interprets the goal and proposes search terms and a metric. The bounded text-emotion path uses a local plan and validates actual labels.
2. The local `workspace-research` MCP gateway searches public Hugging Face and OpenML datasets and looks up papers through arXiv, Semantic Scholar and Crossref. Direct APIs are a fallback when the gateway is unavailable.
3. Python loads the candidate and checks its rows, columns and class count. The agent selects the target, inputs, split and first model.
4. An explicit request to research and train starts the workflow automatically. A separately saved proposal can still be confirmed or cancelled.
5. Python trains on the training split and evaluates on validation data, comparing up to three supported models.
6. The best validation model is retrained and evaluated once on the held-out test split. The experiment, trial metrics and local model artifact are saved, and the chat reports the outcome.

## Limits and results

The workflow supports supervised classification and regression, including list-valued multilabel classification. It supports random, group and chronological splits. Training uses at most 50,000 distinct rows. Public downloads can contain up to 200,000 rows. The proposal identifies the data source and license when available.

For text emotion classification, `dair-ai/emotion` has six labels, sadness, joy, love, anger, fear and surprise. It has no neutral class. The dataset card specifies 16,000 train, 2,000 validation and 2,000 test examples and limits use to educational and research purposes. The workflow loads the train split and creates its own evaluation splits. See the [dataset card](https://huggingface.co/datasets/dair-ai/emotion#licensing-information).

The Runs view records the experiment and validation trials. The Predictions tab can invoke the saved model with input columns. Workflow diagnostics display recorded held-out metrics. Independent diagnostic recomputation requires a saved evaluation snapshot, which this workflow does not currently save.

An objective such as macro F1 above 0.9 is a target, not a guaranteed result. The report distinguishes validation scores from the final held-out score. Model artifacts are stored under the configured AutoML output directory. Multilabel artifacts contain a `pipeline`, `classes` and `target` in a joblib dictionary.

If the server stops during training, ask for workflow status and request a new plan to retry. If public sources are unavailable or no candidate meets the constraints, the agent reports that no training started.

The gateway uses the project Python environment and starts on demand. Install project dependencies with `python -m pip install -e backend` in the project virtual environment. No AI browser is needed for these sources. MCP supplies source metadata, and Python downloads and validates the selected dataset. Source labels, licensing and held-out metrics still need checking.
