from pathlib import Path

import numpy as np
import pytest

import evaluate_model as evaluation


def test_evaluate_reports_accuracy_and_per_image_latency(monkeypatch):
    predictions = iter(np.eye(10)[[0, 2]])
    timestamps = iter([0.0, 0.0, 0.010, 0.010, 0.040, 0.040])

    monkeypatch.setattr(
        evaluation,
        "predict_probabilities",
        lambda *args, **kwargs: next(predictions),
    )
    monkeypatch.setattr(evaluation, "perf_counter", lambda: next(timestamps))

    result,correct = evaluation.evaluate(
        image_paths=[Path("first.png"), Path("second.png")],
        labels=np.array([0, 1]),
        model=None,
        crop_ratios=(1.0,),
    )

    np.testing.assert_array_equal(correct, [True, False])

    assert sum(entry["samples"] for entry in result["per_class"].values()) == 2
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["milliseconds_per_image"] == pytest.approx(20.0)
    assert result["median_ms"] == pytest.approx(20.0)
    assert result["p95_ms"] == pytest.approx(29.0)