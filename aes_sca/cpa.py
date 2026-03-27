import numpy as np
from aes_sim import aes_internal, hamming_weight

def calculate_correlation(x, y):
    """
    Vectorized Pearson correlation.
    x is shape (N, 1) or (N, )
    y is shape (N, 256)
    Returns array of shape (256,) with correlation coefficients.
    """
    x = x.squeeze() # (N,)
    
    # Means
    mean_x = np.mean(x)
    mean_y = np.mean(y, axis=0) # (256,)
    
    # Deviations
    x_dev = x - mean_x
    y_dev = y - mean_y # (N, 256) subtracts (256,) automatically
    
    # Numerator and denominators
    cov = np.sum(x_dev[:, np.newaxis] * y_dev, axis=0)
    var_x = np.sum(x_dev**2)
    var_y = np.sum(y_dev**2, axis=0)
    
    # Handle zero variance division
    denom = np.sqrt(var_x * var_y)
    denom[denom == 0] = 1.0
    
    corr = cov / denom
    return corr

def run_cpa(traces, plaintexts, correct_key):
    """
    Runs CPA on the given traces and returns the rank of the correct key.
    
    Args:
        traces: (N, 1) numpy array
        plaintexts: (N,) numpy array
        correct_key: int
        
    Returns:
        tuple: (best_key_guess, rank_of_correct_key)
    """
    num_traces = len(traces)
    
    # Pre-calculate hypothetical power consumption for all 256 keys
    # shape: (num_traces, 256)
    hypothetical_power = np.zeros((num_traces, 256), dtype=np.uint8)
    
    # We can vectorize this:
    # pt is (N, 1), keys are (1, 256)
    pt_expanded = plaintexts[:, np.newaxis]
    keys_expanded = np.arange(256, dtype=np.uint8)[np.newaxis, :]
    
    imm_val = aes_internal(pt_expanded, keys_expanded)
    hypothetical_power = hamming_weight(imm_val) # (N, 256)
    
    # Compute correlation
    correlations = np.abs(calculate_correlation(traces, hypothetical_power))
    
    # Rank the keys based on correlation
    # argsort sorts ascending, so we reverse it
    sorted_keys = np.argsort(correlations)[::-1]
    
    best_key = sorted_keys[0]
    rank_of_correct_key = np.where(sorted_keys == correct_key)[0][0] + 1
    
    return best_key, int(rank_of_correct_key)
