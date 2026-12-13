"""Historical two-shot prompt, boxed-answer extraction, and first-response scoring."""
import re

EXEMPLARS = [
    "Problem: What is the value of $2 + 3 \\times 4$?\n"
    "Solution: Multiplication comes before addition, so $3 \\times 4 = 12$, "
    "then $2 + 12 = 14$. The final answer is $\\boxed{14}$.",
    "Problem: Simplify $\\frac{6}{8}$.\n"
    "Solution: Divide numerator and denominator by their gcd 2 to get "
    "$\\frac{3}{4}$. The final answer is $\\boxed{\\frac{3}{4}}$.",
]
BOXED_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")


def build_math_prompt(problem, n_shot=2):
    if n_shot not in (0, 1, 2):
        raise ValueError("Only the two released exemplars are available.")
    header = "Solve the following math problem step by step. Put the final answer inside \\boxed{}.\n\n"
    shots = "\n\n".join(EXEMPLARS[:n_shot]) + "\n\n" if n_shot else ""
    return f"{header}{shots}Problem: {problem}\nSolution:"


def extract_boxed(text):
    # Preserve the historical extraction rule for comparability.
    matches = BOXED_RE.findall(text or "")
    return matches[-1].strip() if matches else None


def is_correct(gold, prediction):
    if prediction is None:
        return False
    from math_verify import parse, verify
    try:
        if verify(parse(f"${gold}$"), parse(f"${prediction}$")):
            return True
    except Exception:
        pass
    normalize = lambda s: str(s).replace(" ", "").replace("\\,", "").replace("\\!", "").strip()
    return normalize(gold) == normalize(prediction)


def score_rows(rows, judge=is_correct):
    if not rows:
        raise ValueError("Cannot score an empty prediction file.")
    correct = 0
    for row in rows:
        responses = row.get("completions", [])
        if not responses:
            raise ValueError("Each problem must have at least its first generated response.")
        correct += bool(judge(row["gold"], extract_boxed(responses[0])))
    return {"n": len(rows), "correct_first": correct, "pass@1": correct / len(rows)}
