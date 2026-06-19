import os
import requests
from dotenv import load_dotenv

load_dotenv()

class BusinessProblemSolverAgent:
    def __init__(self, model=None):
        # Use Gemini API configuration
        self.api_key = os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY environment variable is not set. Please check your .env file.")
        # Allow model to be specified or fallback to GEMINI_MODEL env var or default
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        # Gemini API endpoint for generateContent
        self.api_url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        


    def get_zero_shot_prompt(self, problem):
        return (
            "You are an expert Business Problem Solver Agent.\n"
            "Please solve the following business problem and provide a detailed structured response with actionable recommendations.\n\n"
            f"Problem: {problem}"
        )

    def get_few_shot_prompt(self, problem):
        return (
            "You are an expert Business Problem Solver Agent.\n"
            "Please solve the business problem provided. Below are two examples of business problems and how to solve them in a structured way.\n\n"
            "### Example 1\n"
            "Problem: An e-commerce company is experiencing a 15% increase in user churn rate over the last quarter.\n"
            "Solution:\n"
            "- Root Cause Analysis: Identified friction in the checkout process and a lack of post-purchase engagement.\n"
            "- Strategic Recommendations:\n"
            "  1. Simplify Checkout: Reduce fields in the checkout form and add guest checkout option.\n"
            "  2. Loyalty Program: Introduce a rewards system for returning shoppers to increase repeat purchases.\n"
            "  3. Active Re-engagement: Deploy automated email campaigns targeting customers who haven't purchased in 30 days.\n"
            "- Key Metrics to Track: Monthly active users, cart abandonment rate, customer lifetime value.\n\n"
            "### Example 2\n"
            "Problem: A manufacturing company's production lead times have increased by 40% due to supply chain disruptions.\n"
            "Solution:\n"
            "- Root Cause Analysis: Over-reliance on a single supplier for raw materials and transportation bottlenecks.\n"
            "- Strategic Recommendations:\n"
            "  1. Dual Sourcing: Onboard two localized secondary suppliers to mitigate dependency risk.\n"
            "  2. Safety Stock Optimization: Increase buffer inventory for critical parts by 20%.\n"
            "  3. Logistics Partnership: Renegotiate contracts with shipping partners to secure priority lanes.\n"
            "- Key Metrics to Track: Supplier lead time variability, stockout frequency, logistics costs.\n\n"
            "### Problem to Solve\n"
            f"Problem: {problem}\n"
            "Solution:"
        )

    def get_cot_prompt(self, problem):
        return (
            "You are an expert Business Problem Solver Agent.\n"
            "Please solve the business problem provided.\n"
            "You must think through the problem systematically before providing your final recommendations. Follow these steps:\n"
            "1. Root Cause Analysis: Systematically analyze what factors could be causing this issue (internal, external, operational, market).\n"
            "2. Hypothesis Formulation: Formulate hypotheses for the primary drivers of the problem.\n"
            "3. Detailed Strategic Recommendations: Outline structured, actionable strategies to resolve the problem.\n"
            "4. Impact & Implementation: Detail how to implement the strategies and estimate their potential impact.\n\n"
            "Please show your step-by-step thinking process explicitly (using a 'Thinking Process' section) before outputting the final structured solution.\n\n"
            f"Problem: {problem}"
        )

    def solve(self, problem, method="zero_shot", temperature=0.7, top_p=0.9, frequency_penalty=0.0):
        """
        Solves the business problem using the specified prompting method and generation parameters.
        """
        if method == "zero_shot":
            prompt = self.get_zero_shot_prompt(problem)
        elif method == "few_shot":
            prompt = self.get_few_shot_prompt(problem)
        elif method == "cot":
            prompt = self.get_cot_prompt(problem)
        else:
            raise ValueError(f"Unknown prompting method: {method}")

        # Gemini API uses API key in query parameter; only Content-Type header needed
        headers = {
            "Content-Type": "application/json"
        }

        # Gemini generateContent expects 'contents' with role and parts
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}]
                }
            ],
            "generationConfig": {
                "temperature": temperature
            }
        }

        try:
            response = requests.post(self.api_url, json=payload, headers=headers, timeout=30)
            if response.status_code == 200:
                result = response.json()
                # Gemini returns a list of candidates; extract the generated text
                if "candidates" in result and result["candidates"]:
                    return result["candidates"][0]["content"]["parts"][0]["text"]
                else:
                    raise RuntimeError(f"Unexpected Gemini response format: {result}")
            else:
                raise RuntimeError(f"API call failed (status {response.status_code}): {response.text}")
        except Exception as e:
            raise RuntimeError(f"Error calling LLM: {e}")

# Simple test block
if __name__ == "__main__":
    agent = BusinessProblemSolverAgent()
    problem = "A retail company is experiencing a 25% decline in sales over the last six months."
    print("Testing Agent Zero-Shot solve...")
    ans = agent.solve(problem, method="zero_shot", temperature=0.2, top_p=0.5, frequency_penalty=0.0)
    print("Response sample (first 150 chars):")
    print(ans[:150] + "...")
