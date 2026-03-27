import numpy as np
from aes_sim import aes_internal, hamming_weight

def generate_traces(num_traces, fixed_key=None, noise_std=2.0):
    """
    Generates simulated side-channel power traces based on the Hamming Weight
    of the AES S-box output, with added Gaussian noise.
    
    Args:
        num_traces (int): Number of traces to generate.
        fixed_key (int, optional): The fixed 8-bit key to use. If None, a random key is chosen.
        noise_std (float): Standard deviation of the Gaussian noise.
        
    Returns:
        tuple: (traces, plaintexts, keys)
               traces: shape (num_traces, 1) - Simulated power measurements
               plaintexts: shape (num_traces,) - Random plaintext bytes
               keys: shape (num_traces,) - The key used (same for all if fixed_key is an int)
    """
    if fixed_key is None:
        fixed_key = np.random.randint(0, 256)
        
    # Generate random 8-bit plaintexts
    plaintexts = np.random.randint(0, 256, size=num_traces, dtype=np.uint8)
    
    # Keys array
    keys = np.full(num_traces, fixed_key, dtype=np.uint8)
    
    # Calculate target intermediate value: Sbox[pt ^ key]
    intermediate_values = aes_internal(plaintexts, keys)
    
    # Provide the leakage model: Non-linear, heavily biased leakage
    # Traditional CPA universally assumes linear Hamming Weight, so it will struggle.
    # AI (Profiling) will learn the exact leakage profile.
    # We make bit 0 and bit 4 leak more heavily.
    bit0 = (intermediate_values & 0x01)
    bit4 = (intermediate_values & 0x10) >> 4
    hw = hamming_weight(intermediate_values).astype(np.float32)
    
    leakage = hw + 3.0 * bit0 + 2.0 * bit4
    
    # Add Gaussian noise
    noise = np.random.normal(0, noise_std, size=num_traces).astype(np.float32)
    traces = leakage + noise
    
    # Expand dims to make it shape (num_traces, 1) to represent a 1-point side-channel trace
    traces = np.expand_dims(traces, axis=1)
    
    return traces, plaintexts, keys
