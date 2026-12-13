import re

TASKS = {
    "boolq": ("boolq", r"true|false"),
    "piqa": ("piqa", r"solution1|solution2"),
    "siqa": ("social_i_qa", r"answer1|answer2|answer3|answer4|answer5"),
    "hellas": ("hellaswag", r"ending1|ending2|ending3|ending4"),
    "winog": ("winogrande", r"option1|option2"),
    "arce": ("ARC-Easy", r"answer1|answer2|answer3|answer4|answer5"),
    "arcc": ("ARC-Challenge", r"answer1|answer2|answer3|answer4|answer5"),
    "obqa": ("openbookqa", r"answer1|answer2|answer3|answer4|answer5"),
}
TEMPLATE = (
    "Below is an instruction that describes a task. Write a response that appropriately completes the request.  \n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)


def extract_answer(task, sentence):
    matches = re.findall(TASKS[task][1], sentence.strip())
    return matches[0] if matches else ""


def score_task(task, rows):
    if not rows:
        raise ValueError("Cannot score an empty task.")
    correct = 0
    for row in rows:
        gold = extract_answer(task, row["original_answer"])
        if not gold:
            raise ValueError(f"Invalid gold label for {task}.")
        correct += extract_answer(task, row["generated_answer"]) == gold
    return {"n": len(rows), "correct": correct, "accuracy": correct / len(rows)}


def macro_average(results):
    if set(results) != set(TASKS):
        raise ValueError("All eight tasks are required for the reported macro average.")
    return sum(result["accuracy"] for result in results.values()) / 8
