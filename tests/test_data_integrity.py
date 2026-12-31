from types import SimpleNamespace

import joblib
import numpy as np
import pytest
from fastapi import HTTPException

from backend.api.models import _predict_saved
from backend.filecheck import read_tabular


@pytest.mark.parametrize("data", [
    b"x,y\n1,2,3\n4,5,6\n",
    b"x,y\n1,2\n3\n",
    b"x,x,y\n1,2,3\n",
    b'x,y\n1,"unterminated\n',
])
def test_csv_rejects_shape_or_header_corruption(tmp_path, data):
    path = tmp_path / "fixture.csv"
    path.write_bytes(data)
    with pytest.raises(HTTPException) as error:
        read_tabular(path)
    assert error.value.status_code == 400


def test_valid_csv_preserves_multiline_and_explicit_missing_data(tmp_path):
    path = tmp_path / "fixture.csv"
    path.write_bytes(b'\xef\xbb\xbfx,text,y\n1,"comma, here",a\n\n2,"line one\nline two",b\n3,,c\n')
    frame = read_tabular(path)
    assert list(frame.columns) == ["x", "text", "y"]
    assert frame.shape == (3, 3)
    assert frame.loc[0, "text"] == "comma, here"
    assert frame.loc[1, "text"] == "line one\nline two"
    assert frame["text"].isna().iloc[2]


def test_prediction_input_types_use_saved_workflow_schema(monkeypatch):
    class Fake:
        feature_names_in_ = np.array(["value", "category", "comment"])
        named_steps = {"features": SimpleNamespace(transformers_=[
            ("numeric", object(), ["value"]),
            ("categorical", object(), ["category"]),
            ("text0", object(), "comment"),
        ])}

        def predict(self, frame):
            assert frame.iloc[0]["value"] == 2.5
            assert frame.iloc[0]["category"] == ""
            assert frame.iloc[0]["comment"] == ""
            return ["expected"]

    monkeypatch.setattr(joblib, "load", lambda *_: Fake())
    assert _predict_saved("fixture", [{"value": 2.5, "category": None, "comment": None}])["predictions"] == ["expected"]
    for invalid in ("2.5", True, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="finite JSON number"):
            _predict_saved("fixture", [{"value": invalid, "category": "", "comment": ""}])
    with pytest.raises(ValueError, match="JSON text"):
        _predict_saved("fixture", [{"value": 2.5, "category": 1, "comment": ""}])
    with pytest.raises(ValueError, match="exactly these inputs"):
        _predict_saved("fixture", [{"value": 2.5, "category": ""}])
