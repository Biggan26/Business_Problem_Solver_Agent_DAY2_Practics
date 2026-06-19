import os
import json
import argparse
import time
from agent import BusinessProblemSolverAgent
from evaluator import LLMJudge

PROBLEM = "A retail company is experiencing a 25% decline in sales over the last six months."

METHODS = ["zero_shot", "few_shot", "cot"]
TEMPERATURES = [0.2, 0.7, 1.2]
TOP_PS = [0.5, 0.9]
FREQUENCY_PENALTIES = [0.0, 1.0]

def run_benchmark(force=False, results_path="results.json"):
    # Initialize Agent and Judge
    agent = BusinessProblemSolverAgent()
    judge = LLMJudge()

    # Load cached results if they exist and we aren't forcing a run
    if not force and os.path.exists(results_path):
        try:
            with open(results_path, "r", encoding="utf-8") as f:
                results = json.load(f)
            if len(results.get("experiments", [])) == 36:
                print(f"Loaded {len(results['experiments'])} completed experiments from {results_path}.")
                return results
        except Exception as e:
            print(f"Error loading cached results, running benchmark anyway: {e}")

    print("Starting Benchmark Grid Search...")
    print(f"Problem: {PROBLEM}")
    print(f"Total Combinations to Run: 36 (3 Methods x 3 Temps x 2 Top_ps x 2 Freq Penalties)\n")

    experiments = []
    run_idx = 1

    for method in METHODS:
        for temp in TEMPERATURES:
            for top_p in TOP_PS:
                for freq_penalty in FREQUENCY_PENALTIES:
                    print(f"[{run_idx}/36] Running: method={method}, temp={temp}, top_p={top_p}, freq_penalty={freq_penalty}")
                    
                    # Generate response
                    response_text = ""
                    error_msg = None
                    retries = 3
                    
                    for attempt in range(retries):
                        try:
                            response_text = agent.solve(
                                problem=PROBLEM,
                                method=method,
                                temperature=temp,
                                top_p=top_p,
                                frequency_penalty=freq_penalty
                            )
                            break
                        except Exception as e:
                            print(f"  Attempt {attempt + 1} failed: {e}")
                            time.sleep(2)
                            error_msg = str(e)
                    
                    if not response_text:
                        print(f"  [ERROR] Failed to get response after {retries} attempts. Recording failure.")
                        response_text = f"Failed to generate response: {error_msg}"
                        scores = {
                            "accuracy": 0, "accuracy_reason": "Failed to generate response.",
                            "creativity": 0, "creativity_reason": "Failed to generate response.",
                            "clarity": 0, "clarity_reason": "Failed to generate response."
                        }
                    else:
                        # Evaluate response
                        print("  Evaluating response...")
                        scores = judge.evaluate(
                            problem=PROBLEM,
                            prompt_method=method,
                            parameters={"temperature": temp, "top_p": top_p, "frequency_penalty": freq_penalty},
                            response_text=response_text
                        )
                    
                    char_len = len(response_text)
                    word_len = len(response_text.split())
                    
                    # Store experiment results
                    exp_data = {
                        "run_id": run_idx,
                        "method": method,
                        "temperature": temp,
                        "top_p": top_p,
                        "frequency_penalty": freq_penalty,
                        "response": response_text,
                        "char_length": char_len,
                        "word_length": word_len,
                        "scores": scores
                    }
                    experiments.append(exp_data)
                    
                    # Save results incrementally in case of interruption
                    temp_results = {
                        "problem": PROBLEM,
                        "last_updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "experiments": experiments
                    }
                    with open(results_path, "w", encoding="utf-8") as f:
                        json.dump(temp_results, f, indent=2, ensure_ascii=False)
                        
                    run_idx += 1
                    
                    # Small sleep between calls to respect API limits
                    time.sleep(1.0)

    print(f"\nGrid search complete! Results saved to {results_path}.")
    return temp_results

def analyze_best_perf(results):
    experiments = results.get("experiments", [])
    if not experiments:
        return None

    # Calculate total scores
    for exp in experiments:
        scores = exp["scores"]
        exp["total_score"] = scores.get("accuracy", 0) + scores.get("creativity", 0) + scores.get("clarity", 0)

    # Sort by total score descending, then by individual scores
    sorted_exps = sorted(
        experiments, 
        key=lambda x: (
            x.get("total_score", 0), 
            x["scores"].get("accuracy", 0), 
            x["scores"].get("clarity", 0), 
            x["scores"].get("creativity", 0)
        ), 
        reverse=True
    )
    
    best = sorted_exps[0]
    return best, sorted_exps

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the AI Business Problem Solver Agent Benchmark Grid Search.")
    parser.add_argument("--force", action="store_true", help="Force a fresh run of all 36 experiments, bypassing cache.")
    args = parser.parse_args()

    results = run_benchmark(force=args.force)
    best_perf, sorted_all = analyze_best_perf(results)
    
    if best_perf:
        print("\n" + "="*50)
        print("BEST PERFORMING COMBINATION SUMMARY")
        print("="*50)
        print(f"Run ID: {best_perf['run_id']}")
        print(f"Prompting Method: {best_perf['method']}")
        print(f"Parameters: Temp={best_perf['temperature']}, Top_p={best_perf['top_p']}, Freq Penalty={best_perf['frequency_penalty']}")
        print(f"Total Score: {best_perf['total_score']}/30")
        print(f"  - Accuracy: {best_perf['scores']['accuracy']}/10")
        print(f"  - Creativity: {best_perf['scores']['creativity']}/10")
        print(f"  - Clarity: {best_perf['scores']['clarity']}/10")
        print(f"Response Length: {best_perf['word_length']} words ({best_perf['char_length']} chars)")
        print("-"*50)
        print("Justification from Judge:")
        print(f"Accuracy Reason: {best_perf['scores']['accuracy_reason']}")
        print(f"Creativity Reason: {best_perf['scores']['creativity_reason']}")
        print(f"Clarity Reason: {best_perf['scores']['clarity_reason']}")
        print("="*50)
