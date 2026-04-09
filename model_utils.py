import pickle

import numpy as np
import pandas as pd


NUM_LANDMARKS = 21
COORDS_PER_LANDMARK = 3
NUM_FEATURES = NUM_LANDMARKS * COORDS_PER_LANDMARK


def load_model(path):
    """Load a pickled sklearn model from the given file path."""
    with open(path, "rb") as f:
        model = pickle.load(f)
    return model


def extract_landmarks(hand_landmarks):
    """Flatten mediapipe hand landmarks into a 1D list of [x, y, z, ...].

    Parameters
    ----------
    hand_landmarks : mediapipe hand landmarks object
        Must expose a ``.landmark`` attribute that is iterable and each element
        has ``.x``, ``.y``, ``.z`` float attributes.

    Returns
    -------
    list[float]
        Flattened list of length ``NUM_FEATURES`` (63).
    """
    lm = hand_landmarks.landmark
    row = list(
        np.array([[landmark.x, landmark.y, landmark.z] for landmark in lm]).flatten()
    )
    return row


def predict_sign(model, landmarks_row):
    """Run prediction on a single row of landmark features.

    Parameters
    ----------
    model : sklearn estimator
        A fitted model that implements ``predict`` and ``predict_proba``.
    landmarks_row : list[float]
        Flattened landmark features of length ``NUM_FEATURES``.

    Returns
    -------
    tuple[str, float]
        ``(predicted_class, confidence)`` where *confidence* is the
        probability assigned to the predicted class.
    """
    X = pd.DataFrame([landmarks_row])
    asl_class = model.predict(X)[0]
    asl_prob = model.predict_proba(X)[0]
    confidence = float(asl_prob[np.argmax(asl_prob)])
    return asl_class, confidence


def get_box_position(hand_type, image_width, box_width=500):
    """Return the top-left corner for the overlay box.

    Parameters
    ----------
    hand_type : str
        ``'Left'`` or ``'Right'``.
    image_width : int
        Width of the image in pixels.
    box_width : int, optional
        Width of the overlay box (default 500).

    Returns
    -------
    tuple[int, int]
        ``(x, y)`` coordinates for the top-left corner of the box.
    """
    if hand_type == "Left":
        return (0, 0)
    return (image_width - box_width, 0)
