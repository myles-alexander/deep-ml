import numpy as np

def calculate_latency_percentiles(latencies: list[float]) -> dict[str, float]:
    """
    Calculate P50, P95, and P99 latency percentiles.
    
    Args:
        latencies: List of latency measurements
    
    Returns:
        Dictionary with keys 'P50', 'P95', 'P99' containing
        the respective percentile values rounded to 4 decimal places
    """
    if not latencies:
        return {'P50':0.0, 'P95':0.0, 'P99':0.0}
    if len(latencies) == 1:
        return {'P50':50.0, 'P95':50.0, 'P99':50.0}
    
    latencies.sort()
    i50 = 50/100 * (len(latencies)-1) 
    i95 = 95/100 * (len(latencies)-1) 
    i99 = 99/100 * (len(latencies)-1) 

    r50 = int(i50)
    r95 = int(i95)
    r99 = int(i99)

    v50 = round(latencies[r50] + (i50-r50)* (latencies[r50+1]-latencies[r50]),4)
    v95 = round(latencies[r95] + (i95-r95)* (latencies[r95+1]-latencies[r95]),4)
    v99 = round(latencies[r99] + (i99-r99)* (latencies[r99+1]-latencies[r99]),4)

    return {'P50':v50, 'P95':v95, 'P99':v99}


