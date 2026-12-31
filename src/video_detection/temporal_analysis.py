import statistics


def analyze_temporal_consistency(frame_results: list) -> dict:
    """
    Analyse prediction variation across sampled video frames.

    This is statistical temporal analysis, not a learned
    temporal deepfake detection model.
    """

    valid_frames = [
        frame for frame in frame_results
        if frame.get("status") == "analysed"
        and isinstance(frame.get("average_fake_probability"), (int, float))
        and 0 <= frame["average_fake_probability"] <= 1
    ]

    if not valid_frames:
        return {
            "status": "inconclusive",
            "message": "No valid analysed frames available."
        }

    probabilities = [
        float(frame["average_fake_probability"])
        for frame in valid_frames
    ]

    predictions = [
        frame.get("prediction")
        for frame in valid_frames
        if frame.get("prediction") in ("real", "fake")
    ]

    changes = [
        abs(probabilities[i] - probabilities[i - 1])
        for i in range(1, len(probabilities))
    ]

    transitions = sum(
        predictions[i] != predictions[i - 1]
        for i in range(1, len(predictions))
    )

    fake_count = predictions.count("fake")

    return {
        "status": "success",
        "frames_considered": len(valid_frames),
        "mean_fake_probability": round(statistics.mean(probabilities), 6),
        "std_fake_probability": round(
            statistics.pstdev(probabilities), 6
        ),
        "minimum_fake_probability": round(min(probabilities), 6),
        "maximum_fake_probability": round(max(probabilities), 6),
        "mean_absolute_frame_change": round(
            statistics.mean(changes), 6
        ) if changes else 0.0,
        "prediction_transitions": transitions,
        "fake_frame_percentage": round(
            (fake_count / len(predictions)) * 100, 2
        ) if predictions else 0.0,
        "analysis_note": (
            "Statistical variation across sampled frames. "
            "Not a learned temporal model or proof of manipulation."
        )
    }
