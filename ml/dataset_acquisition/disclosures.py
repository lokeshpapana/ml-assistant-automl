"""Source-specific disclosures shown alongside dataset results."""


def dataset_disclosure(summary: dict) -> dict:
    if str(summary.get("name") or "").lower() == "dair-ai/emotion":
        return {**summary, "license": "Educational and research purposes only",
                "limitations": "Six labels: sadness, joy, love, anger, fear and surprise. No neutral class. "
                               "The split configuration has 16,000 train, 2,000 validation and 2,000 test rows. "
                               "This workflow uses the source train split and makes its own evaluation splits.",
                "license_url": "https://huggingface.co/datasets/dair-ai/emotion#licensing-information"}
    return summary
