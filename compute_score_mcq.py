# Regex reward for multiple-choice (A-J) physics/chemistry RL.
#
# No verifier model, no math-verify: the answer is a single option letter, so we
# extract the letter the policy committed to (preferring \boxed{...}) and compare
# it to the gold letter. Wired via:
#   custom_reward_function.path=./compute_score_mcq.py
#   custom_reward_function.name=compute_score
import re


def _extract_boxed(text):
    """Return the content of the LAST \\boxed{...}, brace-balanced, or None."""
    idx = text.rfind("\\boxed")
    if idx == -1:
        return None
    i = text.find("{", idx)
    if i == -1:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
    return None  # unbalanced / truncated


def extract_choice(text):
    """Pull the chosen option letter A-J out of a model response, or None."""
    if not text:
        return None

    boxed = _extract_boxed(text)
    if boxed is not None:
        b = boxed.strip()
        # "D", "(D)", "D:", "\text{D}" -> grab the leading option letter
        m = re.match(r"^\\?text\{?\s*\(?([A-J])\b", b) or re.match(r"^\(?([A-J])\b", b)
        if m:
            return m.group(1)
        m = re.search(r"\b([A-J])\b", b)
        if m:
            return m.group(1)

    # Fallbacks on the tail of the output (no boxed answer / boxed had no letter).
    tail = text[-400:]
    m = re.findall(r"(?:answer|option|choice)\s*(?:is|:|=)?\s*\(?([A-J])\b", tail, re.I)
    if m:
        return m[-1]
    m = re.findall(r"\b([A-J])\b", tail)
    if m:
        return m[-1]
    return None


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    gold = str(ground_truth).strip().upper()
    pred = extract_choice(solution_str)
    if pred is None:
        return 0.0
    return 1.0 if pred.upper() == gold else 0.0
