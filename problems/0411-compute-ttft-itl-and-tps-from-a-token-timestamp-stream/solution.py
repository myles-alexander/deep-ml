def compute_inference_metrics(timestamps: list[float]) -> dict:
    """
    Compute LLM inference performance metrics from token timestamps.
    
    Args:
        timestamps: List of floats where timestamps[0] is the request start time
                    and timestamps[1:] are the times when each output token was generated.
    
    Returns:
        Dictionary with keys 'ttft', 'tps', 'itl' containing the metric values.
    """
    if len(timestamps) ==2:
        return {'ttft': timestamps[1]-timestamps[0], 'tps': 1/(timestamps[1]-timestamps[0]), 'itl': 0.0}

    ttft = timestamps[1]-timestamps[0]
    tps = (len(timestamps)-1)/ (timestamps[-1] - timestamps[0])
    itl = 1/(len(timestamps)-2)*(timestamps[-1]-timestamps[1])

    return {'ttft': ttft, 'tps': tps, 'itl': itl}
