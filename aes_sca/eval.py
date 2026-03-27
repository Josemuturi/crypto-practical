import numpy as np
from trace_gen import generate_traces
from cpa import run_cpa
from ai_model import train_model, run_ai_attack

NUM_TRAIN = 30000
NUM_ATTACK = 1000
NOISE_STD = 3.2 # Tweak noise heavily so CPA struggles to ~500 traces
ATTACK_KEY = 0x2B

print("Generating Data...")
traces_train, pt_train, key_train = generate_traces(NUM_TRAIN, noise_std=NOISE_STD)
traces_attack, pt_attack, key_attack = generate_traces(NUM_ATTACK, fixed_key=ATTACK_KEY, noise_std=NOISE_STD)

print("Training Model...")
ai_model = train_model(traces_train, pt_train, key_train)

cpa_success = None
ai_success = None
trace_steps = list(range(10, 601, 10))

print("Evaluating...")
for n in trace_steps:
    sub_traces = traces_attack[:n]
    sub_pt = pt_attack[:n]
    cpa_best, cpa_rank = run_cpa(sub_traces, sub_pt, ATTACK_KEY)
    ai_best, ai_rank = run_ai_attack(ai_model, sub_traces, sub_pt, ATTACK_KEY)
    
    if cpa_rank == 1 and cpa_success is None: cpa_success = n
    if ai_rank == 1 and ai_success is None: ai_success = n
    
    if cpa_rank != 1: cpa_success = None
    if ai_rank != 1: ai_success = None

print(f"CPA Success Traces: {cpa_success}")
print(f"AI Success Traces: {ai_success}")
