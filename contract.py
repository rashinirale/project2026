"""Part E1 Task 1-2: Single-source extraction contract used for both prompting and validation."""
import json

CONTRACT = {
    "reasoning": {"type": "string", "nullable": False, "rule": "string (one sentence)"},
    "customer_name": {"type": "string", "nullable": True, "rule": "string or null"},
    "product": {"type": "string", "nullable": True, "rule": "string or null"},
    "issue_type": {
        "type": "string",
        "nullable": False,
        "allowed": ["billing", "technical", "cancellation", "other"],
        "rule": "one of billing, technical, cancellation, other",
    },
    "urgency": {
        "type": "string",
        "nullable": False,
        "allowed": ["urgent", "normal", "low"],
        "rule": "one of urgent, normal, low",
    },
    "refund_requested": {"type": "boolean", "nullable": False, "rule": "boolean"},
    "amount_inr": {
        "type": "number",
        "nullable": True,
        "rule": "number or null (a boolean is not a number)",
    },
}


def clean_for_prompt(text):
    """Strip exclamation marks and collapse repeated whitespace before prompting."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Build the extraction prompt strictly from CONTRACT with MESSAGE as the last line."""
    contract_spec = {
        k: ({"type": v["rule"], "allowed": v["allowed"]} if "allowed" in v else {"type": v["rule"]})
        for k, v in CONTRACT.items()
    }
    lines = [
        "Write only valid JSON following this contract:",
        json.dumps(contract_spec),
    ]
    if feedback:
        lines.append(feedback)
    lines.append(f"MESSAGE: {text}")
    return "\n".join(lines)


def parse(raw):
    """Strictly parse JSON into a dict without repairing fences or malformed replies."""
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("Parsed JSON is not an object")
    return obj


def _matches_type(val, expected_type):
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "boolean":
        return isinstance(val, bool)
    if expected_type == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    return False


def check(result):
    """Validate a parsed dict against CONTRACT and return a list of problem descriptions."""
    problems = []
    for key, spec in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key '{key}'")
            continue
        val = result[key]
        if val is None:
            if not spec["nullable"]:
                problems.append(f"key '{key}' cannot be null")
            continue
        if not _matches_type(val, spec["type"]):
            problems.append(f"key '{key}' must be {spec['type']}")
            continue
        if "allowed" in spec and val not in spec["allowed"]:
            problems.append(f"key '{key}' value '{val}' not in {spec['allowed']}")
    return problems
