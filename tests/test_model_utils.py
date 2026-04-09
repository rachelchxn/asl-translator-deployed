"""Unit tests for model_utils module."""

import os
import pickle
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_utils import (
    NUM_FEATURES,
    NUM_LANDMARKS,
    COORDS_PER_LANDMARK,
    extract_landmarks,
    get_box_position,
    load_model,
    predict_sign,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

MODEL_PATH = os.path.join(os.path.dirname(__file__), os.pardir, "asl.pkl")
ASL_CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


@pytest.fixture
def real_model():
    """Load the real ASL model shipped with the repo."""
    from model_utils import load_model

    return load_model(MODEL_PATH)


@pytest.fixture
def dummy_pipeline():
    """Create a small fitted sklearn pipeline for fast tests."""
    scaler = StandardScaler()
    lr = LogisticRegression(max_iter=200)

    rng = np.random.RandomState(42)
    X = rng.randn(52, NUM_FEATURES)
    y = ASL_CLASSES * 2  # 2 samples per class

    pipe = Pipeline([("standardscaler", scaler), ("logisticregression", lr)])
    pipe.fit(X, y)
    return pipe


def _make_hand_landmarks(coords=None):
    """Build a fake hand_landmarks object mimicking mediapipe output.

    Parameters
    ----------
    coords : list[tuple[float, float, float]] | None
        List of (x, y, z) tuples, one per landmark.  Defaults to zeros.
    """
    if coords is None:
        coords = [(0.0, 0.0, 0.0)] * NUM_LANDMARKS

    landmarks = [SimpleNamespace(x=x, y=y, z=z) for x, y, z in coords]
    return SimpleNamespace(landmark=landmarks)


# ---------------------------------------------------------------------------
# Tests – load_model
# ---------------------------------------------------------------------------


class TestLoadModel:
    """Tests for the load_model function."""

    def test_loads_real_model(self, real_model):
        """The shipped asl.pkl should load as a sklearn Pipeline."""
        assert isinstance(real_model, Pipeline)

    def test_model_has_classes(self, real_model):
        """The loaded model must expose 26 letter classes."""
        assert hasattr(real_model, "classes_")
        assert list(real_model.classes_) == ASL_CLASSES

    def test_model_pipeline_steps(self, real_model):
        """The pipeline should have a scaler and a logistic regression."""
        step_names = [name for name, _ in real_model.steps]
        assert "standardscaler" in step_names
        assert "logisticregression" in step_names

    def test_loads_from_temp_pickle(self, dummy_pipeline):
        """load_model should work with any valid pickle path."""
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
            pickle.dump(dummy_pipeline, tmp)
            tmp_path = tmp.name

        try:
            loaded = load_model(tmp_path)
            assert isinstance(loaded, Pipeline)
            assert list(loaded.classes_) == ASL_CLASSES
        finally:
            os.unlink(tmp_path)

    def test_load_model_missing_file_raises(self):
        """Attempting to load a non-existent file should raise."""
        with pytest.raises(FileNotFoundError):
            load_model("/nonexistent/path/model.pkl")


# ---------------------------------------------------------------------------
# Tests – extract_landmarks
# ---------------------------------------------------------------------------


class TestExtractLandmarks:
    """Tests for the extract_landmarks function."""

    def test_output_length(self):
        """Result should have exactly NUM_FEATURES elements."""
        hand = _make_hand_landmarks()
        row = extract_landmarks(hand)
        assert len(row) == NUM_FEATURES

    def test_all_zeros(self):
        """Zeros in → zeros out."""
        hand = _make_hand_landmarks()
        row = extract_landmarks(hand)
        assert all(v == 0.0 for v in row)

    def test_known_values(self):
        """Values should be flattened in [x, y, z, x, y, z, ...] order."""
        coords = [(float(i), float(i + 1), float(i + 2)) for i in range(NUM_LANDMARKS)]
        hand = _make_hand_landmarks(coords)
        row = extract_landmarks(hand)

        # First landmark
        assert row[0] == 0.0
        assert row[1] == 1.0
        assert row[2] == 2.0
        # Second landmark
        assert row[3] == 1.0
        assert row[4] == 2.0
        assert row[5] == 3.0

    def test_returns_list(self):
        """Return type should be a plain Python list."""
        hand = _make_hand_landmarks()
        row = extract_landmarks(hand)
        assert isinstance(row, list)

    def test_negative_coordinates(self):
        """Negative coordinate values should be preserved."""
        coords = [(-0.5, -0.3, -0.1)] * NUM_LANDMARKS
        hand = _make_hand_landmarks(coords)
        row = extract_landmarks(hand)
        assert row[0] == pytest.approx(-0.5)
        assert row[1] == pytest.approx(-0.3)
        assert row[2] == pytest.approx(-0.1)

    def test_large_coordinates(self):
        """Coordinates outside [0, 1] should still work (mediapipe can
        produce values > 1 for landmarks partially off-screen)."""
        coords = [(1.5, 2.0, -0.5)] * NUM_LANDMARKS
        hand = _make_hand_landmarks(coords)
        row = extract_landmarks(hand)
        assert len(row) == NUM_FEATURES
        assert row[0] == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# Tests – predict_sign
# ---------------------------------------------------------------------------


class TestPredictSign:
    """Tests for the predict_sign function."""

    def test_returns_class_and_confidence(self, dummy_pipeline):
        """Should return a (class_str, confidence_float) tuple."""
        row = [0.0] * NUM_FEATURES
        cls, conf = predict_sign(dummy_pipeline, row)
        assert isinstance(cls, str)
        assert isinstance(conf, float)

    def test_class_in_alphabet(self, dummy_pipeline):
        """Predicted class must be one of A–Z."""
        row = [0.0] * NUM_FEATURES
        cls, _ = predict_sign(dummy_pipeline, row)
        assert cls in ASL_CLASSES

    def test_confidence_range(self, dummy_pipeline):
        """Confidence should be in (0, 1]."""
        row = [0.0] * NUM_FEATURES
        _, conf = predict_sign(dummy_pipeline, row)
        assert 0.0 < conf <= 1.0

    def test_real_model_prediction(self, real_model):
        """The real model should produce a valid prediction on dummy data."""
        row = [0.0] * NUM_FEATURES
        cls, conf = predict_sign(real_model, row)
        assert cls in ASL_CLASSES
        assert 0.0 < conf <= 1.0

    def test_different_inputs_can_differ(self, dummy_pipeline):
        """Different inputs should be able to produce different predictions."""
        row_a = [0.0] * NUM_FEATURES
        row_b = [1.0] * NUM_FEATURES
        cls_a, _ = predict_sign(dummy_pipeline, row_a)
        cls_b, _ = predict_sign(dummy_pipeline, row_b)
        # At minimum both must be valid; they *may* differ
        assert cls_a in ASL_CLASSES
        assert cls_b in ASL_CLASSES

    def test_prediction_is_deterministic(self, dummy_pipeline):
        """Same input should always yield the same output."""
        row = [0.5] * NUM_FEATURES
        results = [predict_sign(dummy_pipeline, row) for _ in range(5)]
        assert all(r == results[0] for r in results)

    def test_predict_with_random_landmarks(self, real_model):
        """Random but correctly-shaped input should not error."""
        rng = np.random.RandomState(99)
        row = rng.rand(NUM_FEATURES).tolist()
        cls, conf = predict_sign(real_model, row)
        assert cls in ASL_CLASSES
        assert 0.0 < conf <= 1.0


# ---------------------------------------------------------------------------
# Tests – get_box_position
# ---------------------------------------------------------------------------


class TestGetBoxPosition:
    """Tests for the get_box_position function."""

    def test_left_hand_at_origin(self):
        """Left hand box should start at (0, 0)."""
        pos = get_box_position("Left", 1280)
        assert pos == (0, 0)

    def test_right_hand_offset(self):
        """Right hand box should start at (image_width - box_width, 0)."""
        pos = get_box_position("Right", 1280)
        assert pos == (1280 - 500, 0)

    def test_right_hand_custom_box_width(self):
        """Custom box_width should be respected."""
        pos = get_box_position("Right", 1280, box_width=300)
        assert pos == (1280 - 300, 0)

    def test_left_hand_always_origin_regardless_of_width(self):
        """Left hand position should not depend on image width."""
        for width in [640, 1280, 1920]:
            assert get_box_position("Left", width) == (0, 0)

    def test_right_hand_narrow_image(self):
        """When image is narrower than box, x can go negative."""
        pos = get_box_position("Right", 200, box_width=500)
        assert pos == (-300, 0)

    def test_y_is_always_zero(self):
        """The y coordinate should always be 0."""
        assert get_box_position("Left", 1000)[1] == 0
        assert get_box_position("Right", 1000)[1] == 0


# ---------------------------------------------------------------------------
# Tests – constants
# ---------------------------------------------------------------------------


class TestConstants:
    """Verify module-level constants are consistent."""

    def test_num_features(self):
        assert NUM_FEATURES == 63

    def test_num_landmarks(self):
        assert NUM_LANDMARKS == 21

    def test_coords_per_landmark(self):
        assert COORDS_PER_LANDMARK == 3

    def test_feature_product(self):
        assert NUM_FEATURES == NUM_LANDMARKS * COORDS_PER_LANDMARK


# ---------------------------------------------------------------------------
# Integration-style tests
# ---------------------------------------------------------------------------


class TestEndToEnd:
    """Combine extract_landmarks → predict_sign with the real model."""

    def test_landmarks_to_prediction(self, real_model):
        """Full pipeline: fake landmarks → extract → predict."""
        coords = [(0.5, 0.5, 0.0)] * NUM_LANDMARKS
        hand = _make_hand_landmarks(coords)
        row = extract_landmarks(hand)
        cls, conf = predict_sign(real_model, row)
        assert cls in ASL_CLASSES
        assert 0.0 < conf <= 1.0

    def test_random_landmarks_to_prediction(self, real_model):
        """Full pipeline with random landmarks."""
        rng = np.random.RandomState(7)
        coords = [(rng.rand(), rng.rand(), rng.rand()) for _ in range(NUM_LANDMARKS)]
        hand = _make_hand_landmarks(coords)
        row = extract_landmarks(hand)
        assert len(row) == NUM_FEATURES
        cls, conf = predict_sign(real_model, row)
        assert cls in ASL_CLASSES
        assert 0.0 < conf <= 1.0
