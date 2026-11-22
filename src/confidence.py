"""Observable input quality, deliberately distinct from prediction probability."""

def tracking_confidence(result: dict) -> dict:
    coverage = float(result["original_coverage"])
    return {
        "tracking_confidence_percent": round(100 * coverage, 1),
        "confidence_definition": "Percentage of original frames with finite shoulder, elbow and wrist coordinates and all three DeepLabCut likelihoods above the configured cutoff. Interpolated frames do not count.",
        "prediction_confidence_percent": None,
    }
