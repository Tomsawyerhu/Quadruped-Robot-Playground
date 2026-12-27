"""Keep provider reasoning metadata in the audit, outside the execution view."""
import re

_LEADING_THINK = re.compile(r"^\s*<think>.*?(?:</think>|\Z)", re.IGNORECASE | re.DOTALL)
POLICY = "ignore_returned_reasoning"


def visible_output(output):
    """Preserve the original order and tool arguments of actionable output."""
    visible = []
    for item in output:
        if item.get("type") == "reasoning":
            continue
        if item.get("type") != "message" or not isinstance(item.get("content"), list):
            visible.append(item)
            continue
        content = []
        for part in item["content"]:
            text = part.get("text") if isinstance(part, dict) and part.get("type") == "output_text" else None
            if isinstance(text, str) and _LEADING_THINK.match(text):
                remainder = _LEADING_THINK.sub("", text, count=1).lstrip()
                if remainder:
                    content.append(dict(part, text=remainder))
            else:
                content.append(part)
        if content == item["content"]:
            visible.append(item)
        elif content:
            visible.append(dict(item, content=content))
    return visible


def execution_output(output, usage, report):
    """Count the provider's reported reasoning without making it a robot action."""
    visible = visible_output(output)
    reasoning = (usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0
    report["reasoning_reply_policy"] = POLICY
    report["reported_reasoning_tokens"] = report.get("reported_reasoning_tokens", 0) + reasoning
    report["ignored_reasoning_replies"] = report.get("ignored_reasoning_replies", 0) + int(bool(reasoning) or visible != output)
    return visible
