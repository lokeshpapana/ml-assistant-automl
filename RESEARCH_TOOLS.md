# Public research and dataset tools

These chat commands use explicit public search terms, not workspace files, stored
chat, local data or model/provider credentials.

- `Find papers on machine learning validation` or `Research evidence: machine learning validation`
  searches existing arXiv, Semantic Scholar and Crossref paths plus Europe PMC
  PubMed literature. Exact identifiers and matching titles are checked using
  catalog metadata; results have source URLs, evidence status, and metadata
  hashes. These checks do not independently establish scientific validity or
  reproduce a paper's experiments. Optional existing model synthesis remains
  separately configured and should produce hypotheses, not claimed proof.
- `Find datasets for: iris` (or `Dataset search: iris`) searches public
  OpenML, Hugging Face and DataCite catalogs. The report lists candidate IDs,
  source links, declared licenses, and catalog-reported dimensions/missing counts
  where available. OpenML name lookup is exact, Hugging Face repo search and
  DataCite phrase queries are bounded. An empty search does not prove no dataset
  exists. Public metadata is not a license or contents verification.
- `Show latest dataset search` opens the saved result from the selected session.
- Eligible Hugging Face results expose a command such as `Gather sample D2`.
  This prepares a request without accessing data rows. Only an exact
  `Confirm gather sample D2` within five minutes can gather that selected
  candidate, and cancellation is `Cancel gather sample`. The command rechecks
  repository identity, public/ungated status, revision and a supported declared
  permissive license; no API keys are needed.
- The public Dataset Viewer is used to retrieve at most 100 contiguous first
  train rows, one unambiguous configuration, a scalar rectangular table, and
  a bounded JSON size. A local JSON sample is registered only after exact byte
  readback and value/schema validation, with source, SHA-256, missing/duplicate
  counts and a preview-only marker. Unknown or unsupported licenses,
  inaccessible repositories, ambiguous configurations, truncated/media rows,
  schema/value coercion and source drift are rejected. The viewer does not
  expose proof of the cache revision; the sample is not a random or
  representative full dataset. The application excludes preview-only samples
  from normal automated selection, staging, full acquisition and experiments.
- Existing separately approved full dataset acquisition stays available for
  appropriate sources. The new bounded sample command does not replace that
  workflow and does not stage, train or back up data to cloud storage.

Public catalog documentation:
[OpenML REST](https://docs.openml.org/ecosystem/Rest/),
[Hugging Face Dataset Viewer](https://huggingface.co/docs/dataset-viewer/quick_start),
[DataCite REST](https://support.datacite.org/docs/api),
[Europe PMC REST](https://dev.europepmc.org/RestfulWebService).

## Action-first workspace chat

- `List datasets`, `Show dataset profile`, `List runs`, `List experiments`,
  `List models`, `Show run status` and `Show saved run metrics` return
  stored, project/session-scoped records directly. They don't require a provider
  round trip. Metrics are described as held-out only when a completed linked
  experiment actually records that split; otherwise the saved metric is
  explicitly marked as having unverified evaluation scope.
- `Train my uploaded dataset to predict target using MAE` and the synthetic demo
  retain their existing local validation, comparison, and run-bound prediction
  workflow. Preview-only discovery samples cannot be selected by the local
  auto-trainer. Use a full screened dataset for meaningful training.
- Search queries are draftable from chat; only a sent explicit query contacts the
  public tools. Preparing a bounded sample doesn't download rows; the separate
  candidate-specific confirmation does. Existing provider opt-in controls stay.
- Model tool requests are checked against the selected workspace, offered tools,
  and explicit action intent. An unsupported action or rejected result must not
  be presented as success. Identity and private cloud-backup controls remain
  owner-facing, outside model tool calls.
