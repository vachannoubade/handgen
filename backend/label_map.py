GESTURE_LABELS = {
    "WATER": {
        "text": "Water",
        "language": "en-IN"
    },
    "HELP": {
        "text": "Help",
        "language": "en-IN"
    },
    "THANK_YOU": {
        "text": "Thank You",
        "language": "en-IN"
    },
    "HELLO": {
        "text": "Hello",
        "language": "en-IN"
    }
}


def get_gesture_text(gesture):
    return GESTURE_LABELS.get(
        gesture,
        {
            "text": "Unknown gesture",
            "language": "en-IN"
        }
    )