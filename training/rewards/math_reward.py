"""Math RLVR reward (dense version to keep GRPO advantage non-zero).

Reward composition (max 1.0):
  - correctness  = 1.0 if final answer matches ground truth (math-verify or
                   string equivalence), else 0.0  -- weighted 0.7
  - has_boxed    = 0.15 if completion contains a \\boxed{...}
  - has_reasoning= 0.10 if completion has at least 50 chars of text before the
                   boxed answer (or 50 chars total if no boxed)
  - has_attempt  = 0.05 if completion has at least 20 non-whitespace chars

The dense shaping is deliberate: with the original sparse 0/1 reward, base
Llama-3.2-3B's pass rate (~4% on MATH level 1-3) means most groups of 8
generations have all-zero reward, advantage collapses to 0, and GRPO can't
move. Even partially-correct attempts now get a small positive reward, so
group variance is non-zero and gradients flow.

`label` is the ground-truth answer string (e.g. "42", "\\frac{1}{2}", "x+1").
"""
import re

try:
    from math_verify import parse, verify
    _HAS_MV = True
except Exception:
    _HAS_MV = False


_BOXED_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")

W_CORRECT = 0.70
W_BOXED = 0.15
W_REASONING = 0.10
W_ATTEMPT = 0.05

MIN_REASONING_CHARS = 50
MIN_ATTEMPT_CHARS = 20


def _extract_boxed(text):
    matches = _BOXED_RE.findall(text or "")
    return matches[-1].strip() if matches else None


def _string_equiv(a, b):
    if a is None or b is None:
        return False
    norm = lambda s: s.replace(" ", "").replace("\\,", "").replace("\\!", "").strip()
    a, b = norm(a), norm(b)
    return a == b or a.lstrip("0") == b.lstrip("0")


_FINAL_ANSWER_PATTERNS = [
    re.compile(r"(?:final answer|the answer)\s*(?:is|=|:)\s*\$?([^\s\n.,$]+)", re.I),
    re.compile(r"answer\s*[=:]\s*\$?([^\s\n.,$]+)", re.I),
]


def _extract_loose(text):
    """Try multiple ways to extract a candidate final answer from free text."""
    for pat in _FINAL_ANSWER_PATTERNS:
        m = pat.findall(text or "")
        if m:
            return m[-1].strip().strip("$\\")
    return None


def _correct(completion, gt):
    if _HAS_MV:
        try:
            gold = parse(f"\\boxed{{{gt}}}")
            cand = parse(completion)
            if verify(gold, cand):
                return True
        except Exception:
            pass
    pred = _extract_boxed(completion)
    if pred is not None and _string_equiv(pred, gt):
        return True
    # Fallback: parse "the answer is X" / "final answer: X" / etc.
    loose = _extract_loose(completion)
    if loose is not None and _string_equiv(loose, gt):
        return True
    return False


def math_reward(completion, label):
    """label: ground-truth answer string. Returns float in [0, 1.0]."""
    text = completion or ""
    gt = label if isinstance(label, str) else str(label)
    score = 0.0

    # Attempt: any non-trivial output
    if len(text.strip()) >= MIN_ATTEMPT_CHARS:
        score += W_ATTEMPT

    # Boxed presence
    boxed = _extract_boxed(text)
    if boxed is not None:
        score += W_BOXED
        # Reasoning: text before \boxed{}
        boxed_start = text.rfind("\\boxed{")
        pre = text[:boxed_start].strip()
        if len(pre) >= MIN_REASONING_CHARS:
            score += W_REASONING
    else:
        # No boxed — reward reasoning only if total length is meaningful
        if len(text.strip()) >= MIN_REASONING_CHARS:
            score += W_REASONING * 0.5  # half credit

    # Correctness
    if _correct(text, gt):
        score += W_CORRECT

    return score
