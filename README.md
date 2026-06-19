# AI Business Problem Solver Agent - Prompt & Parameter Benchmark

This project is a benchmarking framework designed to evaluate and compare different **Prompt Engineering methods** and **Model Hyperparameters** for an AI Agent solving business problems.

The target business problem is:  
> *"A retail company is experiencing a 25% decline in sales over the last six months."*

---

## 🚀 Overview

The framework performs a grid search of **36 unique combinations**:
1. **Prompting Methods (3):** Zero-Shot, Few-Shot, and Chain-of-Thought (CoT) prompting.
2. **Temperature (3):** `0.2` (Deterministic/Logical), `0.7` (Balanced), and `1.2` (Creative/Erratic).
3. **Top_p (2):** `0.5` and `0.9` (Nucleus sampling threshold).
4. **Frequency Penalty (2):** `0.0` (Standard) and `1.0` (Prevent repetition).

For each combination, the agent generates a consultation report, and an **LLM-as-a-judge** evaluates the response from 1 to 10 on:
* **Accuracy:** Logical reasoning, commercial viability, and specificity to the retail decline.
* **Creativity:** Originality and innovation of the strategic recommendations.
* **Clarity:** Quality of layout, structure, and executive readiness.

---

## 📂 Project Structure

```
Agent_with_parameter/
├── agent.py          # Contains BusinessProblemSolverAgent class & prompts
├── evaluator.py      # Contains LLMJudge class for auto-grading via LLM
├── benchmark.py      # Grid search runner; orchestrates runs and caches output
├── app.py            # Streamlit dashboard for interactive data visualization
├── .env              # Environment file containing Groq / Gemini API Keys
├── results.json      # Cached JSON dataset from the grid search runs
└── README.md         # Documentation (this file)
```

---

## 🔧 Installation & Setup

1. **Verify Python Installation:**
   Python 3.10+ is recommended. Check your version:
   ```bash
   python --version
   ```

2. **Install Required Packages:**
   Install dependencies using `pip`:
   ```bash
   pip install requests streamlit pandas plotly python-dotenv
   ```

3. **Configure Environment Variables:**
   A `.env` file should be located in the root of the project with your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

---

## 🏃 How to Run

### 1. Execute the Benchmark Grid Search
Run the orchestrator script to generate or update the benchmark data. It runs all 36 configurations, invokes the judge, and saves results in `results.json`.

* **Standard run (uses cached `results.json` if already fully populated):**
  ```bash
  python benchmark.py
  ```

* **Force a fresh run (ignores cache and makes API calls):**
  ```bash
  python benchmark.py --force
  ```

### 2. Launch the Streamlit Analytical Dashboard
Launch the interactive visual dashboard to explore average performance by method, hyperparameter impact lines, leaderboards, and read individual run outputs.

```bash
streamlit run app.py
```
After running, Streamlit will print a local URL (usually `http://localhost:8501`) to open in your browser.

---

## 🧪 Testing

To run simple sanity checks for the individual agent or evaluator modules:

1. **Test the Agent alone:**
   ```bash
   python agent.py
   ```
   *Expected output:* Prints the agent's Zero-Shot response to the console.

2. **Test the Evaluator alone:**
   ```bash
   python evaluator.py
   ```
   *Expected output:* Evaluates a sample response and prints a structured JSON containing scores and justifications.
