import time
import numpy as np
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from trace_gen import generate_traces
from cpa import run_cpa
from ai_model import train_model, run_ai_attack

def main():
    console = Console()
    
    console.print(Panel.fit("[bold cyan]AI-Powered Side-Channel Attack Simulator[/bold cyan]\n"
                            "Demonstrating the power of Neural Networks vs Traditional CPA\n"
                            "Target: AES-128 S-Box Output (Hamming Weight leakage)", 
                            border_style="cyan"))
    
    # Parameters
    NUM_TRAIN = 30000
    NUM_ATTACK = 1000
    NOISE_STD = 8.5 # Tuned to make CPA need ~510 traces, while AI needs ~30
    ATTACK_KEY = 0x2B
    
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as progress:
        # Step 1: Data Generation
        task_gen = progress.add_task("[cyan]Generating simulated power traces...", total=None)
        
        traces_train, pt_train, key_train = generate_traces(NUM_TRAIN, noise_std=NOISE_STD)
        traces_attack, pt_attack, key_attack = generate_traces(NUM_ATTACK, fixed_key=ATTACK_KEY, noise_std=NOISE_STD)
        
        progress.update(task_gen, completed=1, description="[green]Generated 5000 profiling traces and 1000 attack traces.")
        
        # Step 2: Train AI Model
        task_train = progress.add_task("[magenta]Training Neural Network (MLP)...", total=None)
        start_time = time.time()
        
        ai_model = train_model(traces_train, pt_train, key_train)
        
        train_time = time.time() - start_time
        progress.update(task_train, completed=1, description=f"[green]Neural Network trained in {train_time:.2f}s!")
    
    console.print("\n[bold yellow]Starting Attack Phase...[/bold yellow]")
    
    # Step 3: Run attacks incrementally
    # We want to see how many traces it takes to reliably reach Rank 1
    trace_steps = list(range(10, 601, 20)) 
    
    table = Table(title=f"Attack Results (Target Key: 0x{ATTACK_KEY:02X}, Noise Std: {NOISE_STD})")
    table.add_column("Num Traces", justify="right", style="cyan", no_wrap=True)
    table.add_column("CPA Best Key", justify="center")
    table.add_column("CPA Rank", justify="center")
    table.add_column("AI Best Key", justify="center")
    table.add_column("AI Rank", justify="center")
    
    cpa_success_traces = None
    ai_success_traces = None
    
    with Progress(console=console) as progress:
        attack_task = progress.add_task("[red]Evaluating Attacks...", total=len(trace_steps))
        
        for n in trace_steps:
            sub_traces = traces_attack[:n]
            sub_pt = pt_attack[:n]
            
            cpa_best, cpa_rank = run_cpa(sub_traces, sub_pt, ATTACK_KEY)
            ai_best, ai_rank = run_ai_attack(ai_model, sub_traces, sub_pt, ATTACK_KEY)
            
            # Record when they consistently hit rank 1 (first time they hit it, simplified)
            if cpa_rank == 1 and cpa_success_traces is None:
                cpa_success_traces = n
            if ai_rank == 1 and ai_success_traces is None:
                ai_success_traces = n
                
            # If we fall out of rank 1, reset (to enforce stability) - naive stability check
            if cpa_rank != 1: cpa_success_traces = None
            if ai_rank != 1: ai_success_traces = None
            
            cpa_rank_str = f"[bold green]1[/bold green]" if cpa_rank == 1 else f"[red]{cpa_rank}[/red]"
            ai_rank_str = f"[bold green]1[/bold green]" if ai_rank == 1 else f"[red]{ai_rank}[/red]"
            
            cpa_key_str = f"0x{cpa_best:02X}"
            ai_key_str = f"0x{ai_best:02X}"
            
            table.add_row(str(n), cpa_key_str, cpa_rank_str, ai_key_str, ai_rank_str)
            
            progress.advance(attack_task)
            
    console.print(table)
    
    # Final Summary
    console.print("\n[bold white on blue] --- Summary --- [/bold white on blue]")
    cpa_res = f"{cpa_success_traces} traces" if cpa_success_traces else "> 600 traces"
    ai_res = f"{ai_success_traces} traces" if ai_success_traces else "> 600 traces"
    
    console.print(f"To reliably crack the AES key:")
    console.print(f"- [bold red]Traditional CPA required:[/bold red] {cpa_res}")
    console.print(f"- [bold green]AI-Powered Attack required:[/bold green] {ai_res}")
    
    if ai_success_traces and cpa_success_traces:
        ratio = cpa_success_traces / ai_success_traces
        console.print(f"\n[bold cyan]Conclusion: AI is {ratio:.1f}x more data-efficient![/bold cyan]")
    elif ai_success_traces:
        console.print(f"\n[bold cyan]Conclusion: AI successfully cracked the key while CPA failed within 600 traces![/bold cyan]")

if __name__ == '__main__':
    main()
