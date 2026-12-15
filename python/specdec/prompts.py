"""A small, fixed prompt set for measuring acceptance rates by task type.

These are hand-written prompts in the style of HumanEval (code), GSM8K (math)
and MT-Bench (chat), used by the Python scripts. The C++ benchmarks use real
HumanEval/GSM8K/MT-Bench prompts instead (scripts/make_bench_prompts.py).
"""

PROMPTS: dict[str, list[str]] = {
    "code": [
        "Write a Python function `is_palindrome(s: str) -> bool` that ignores case and non-letters. Include a docstring.",
        "Write a Python function that returns the n-th Fibonacci number using iteration, then show two example calls.",
        "Implement binary search in Python as `binary_search(arr, target)` returning the index or -1.",
        "Write a C++ function that reverses a std::vector<int> in place without using std::reverse.",
        "Write a Python class `Stack` with push, pop, peek and is_empty methods.",
    ],
    "math": [
        "A shop sells pencils at 3 for $1. How much do 27 pencils cost? Explain step by step.",
        "Sara has 12 apples. She gives a third to Tom and half of the rest to Ana. How many apples does she have left? Think step by step.",
        "A train travels 180 km in 2.5 hours. What is its average speed in km/h? Show your work.",
        "If 5 workers build a wall in 8 days, how many days do 10 workers need, at the same rate? Explain.",
        "What is 15% of 240, plus 1/4 of 96? Solve step by step.",
    ],
    "chat": [
        "What are three tips for staying focused while studying?",
        "Write a short, friendly email inviting a coworker to lunch on Friday.",
        "Explain what a black hole is to a ten-year-old.",
        "Suggest a weekend itinerary for a first visit to a big city.",
        "What is the difference between a virus and a bacterium?",
    ],
}
