import joblib
import numpy as np
import pandas as pd

from src.detect import detect_infer


def test_tokenize_basic():
    assert detect_infer.tokenize_basic("Salut  mon pote") == ["salut", "mon", "pote"]


def test_batch_preserves_columns_and_applies_threshold(tmp_path, monkeypatch):
    source = tmp_path / "sentences.csv"
    source.write_text("id,text\n1,Salut mon pote\n2,Une meuf\n", encoding="utf-8")
    target = tmp_path / "results" / "scores.csv"
    (tmp_path / "lr_head.joblib").touch()

    class Classifier:
        def predict_proba(self, texts):
            assert texts == ["Salut mon pote", "Une meuf"]
            return np.array([[0.4, 0.6], [0.3, 0.7]])

    monkeypatch.setattr(joblib, "load", lambda path: Classifier())
    monkeypatch.setattr(detect_infer, "_embed_sfr_mistral", lambda texts, **kwargs: texts)
    detect_infer.main([
        "--infile", str(source), "--outfile", str(target),
        "--head_dir", str(tmp_path), "--threshold", "0.7",
    ])
    scores = pd.read_csv(target)
    assert scores["id"].tolist() == [1, 2]
    assert scores["prob"].tolist() == [0.6, 0.7]
    assert scores["pred"].tolist() == [0, 1]
