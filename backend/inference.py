
from .label_map import get_gesture_text


def get_prediction(sensor_data):
    """
    Prediction adapter.
    Currently uses a placeholder.
    Member 3's trained ML model will be connected here.
    """

    # Temporary prediction
    gesture = "UNKNOWN"
    confidence = 0.0

    label_info = get_gesture_text(gesture)

    return {
        "gesture": gesture,
        "confidence": confidence,
        "text": label_info["text"],
        "language": label_info["language"],
        "is_mock": True
    }
