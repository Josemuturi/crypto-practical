import numpy as np
from sklearn.neural_network import MLPClassifier
from aes_sim import aes_internal, hamming_weight

def train_model(traces_train, plaintexts_train, keys_train):
    """
    Trains an MLP classifier on the profiling set.
    The labels are the intermediate values (256 classes).
    
    Args:
        traces_train: (N, 1)
        plaintexts_train: (N,)
        keys_train: (N,)
        
    Returns:
        trained sklearn MLPClassifier model
    """
    # Calculate intermediate values (0-255)
    imm_val = aes_internal(plaintexts_train, keys_train)
    labels = imm_val
    
    # Setup the neural network
    model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500,
                          random_state=42, learning_rate_init=0.005)
    
    # Train
    model.fit(traces_train, labels)
    
    return model

def run_ai_attack(model, traces, plaintexts, correct_key):
    """
    Runs the ML attack phase.
    
    Args:
        model: trained MLP classifier
        traces: (N, 1)
        plaintexts: (N,)
        correct_key: int
        
    Returns:
        tuple: (best_key_guess, rank_of_correct_key)
    """
    num_traces = len(traces)
    
    # Get probabilities for all 256 intermediate value classes
    # shape: (N, 256)
    probabilities = model.predict_proba(traces)
    
    # Add a small epsilon to avoid log(0)
    epsilon = 1e-12
    log_probs = np.log(probabilities + epsilon) # (N, 256)
    
    key_scores = np.zeros(256, dtype=np.float64)
    
    # Test all 256 keys
    for k in range(256):
        # Determine the hypothetical intermediate value for this key
        hyp_imm = aes_internal(plaintexts, k) # (N,)
        
        # Accumulate log probabilities for the hypothetical intermediate class
        trace_indices = np.arange(num_traces)
        scores = log_probs[trace_indices, hyp_imm]
        
        # Sum log probabilities
        key_scores[k] = np.sum(scores)
        
    # Rank the keys based on scores
    # argsort sorts ascending, so we reverse it
    sorted_keys = np.argsort(key_scores)[::-1]
    
    best_key = sorted_keys[0]
    rank_of_correct_key = np.where(sorted_keys == correct_key)[0][0] + 1
    
    return best_key, int(rank_of_correct_key)
