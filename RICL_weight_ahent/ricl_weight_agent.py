"""Select a decoded RICL weight from camera views and candidate actions."""

import argparse
import base64
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


DEFAULT_BASE_URL = "https://api.openai.com/v1"
ACTION_LABELS = ("model", "example", "original", "square_root", "quarter_root")
SELECTABLE = frozenset((*ACTION_LABELS[2:], "hold"))
HISTORY_LENGTH = 3
SYSTEM_PROMPT = """You supervise RICL manipulation in the LIBERO simulator. Each turn covers a maximum
of ten control steps: RICL executes the first five displayed actions, then replans
with your chosen weight. Select only one of valid_choices. The model-only and
demonstration actions are references. original uses the normal demonstration
weight, square_root increases it, and quarter_root increases it further.

Read all four views. Use the instruction to identify the target and destination.
The upper views are current, and the lower views are the retrieved demonstration.
The colored lines are approximate translation paths. Compare approach direction,
clearance, and the timing of the gripper. The axis values are normalized commands,
not world distances. A positive gripper command closes and a negative one opens.

While reaching, keep the gripper open and align with the actual grasp point. For
the salad dressing bottle, approach the visible green cap and neck, not a nearby
container. Close once the neck is between the fingers. If contact looks secure,
lift with the gripper closed before moving sideways. Carry the object over the
destination, lower inside, and release. Increase the example weight when its
candidate corrects a specific problem such as target drift, lateral error, poor
clearance, premature closing, or premature release. Prefer original if progress
is already good and the boosted actions provide no clear improvement. Compare
the actual candidates: a stronger weight can produce a worse plan. After a slip
or a fall, judge the new pose and favor a viable reapproach over blindly following
an upright demonstration. Brief prior decisions are context and may be wrong.

Return a JSON object with exactly two keys: "choice" (one of valid_choices) and
"reason" (one short sentence citing the visible cue and the chosen motion).
Return only the JSON object, with no code fence or additional text.
"""


def action_summary(candidates):
    summary = {}
    for label in ACTION_LABELS:
        candidate = candidates[label]
        if not candidate["valid"]:
            summary[label] = {"valid": False}
            continue
        actions = candidate["actions"][:5]
        clipped = [[max(-1.0, min(1.0, value)) for value in action] for action in actions]
        summary[label] = {
            "valid": True,
            "xyz_sum": [round(sum(axis), 2) for axis in zip(*(row[:3] for row in clipped))],
            "rotation_sum": [round(sum(axis), 2) for axis in zip(*(row[3:6] for row in clipped))],
            "gripper": [round(row[-1], 2) for row in clipped],
        }
        if "weight" in candidate:
            summary[label]["weight"] = round(candidate["weight"], 4)
    return summary


class WeightAgent:
    def __init__(self, model, base_url=None):
        self.model = model.strip()
        self.base_url = (base_url or os.getenv("RICL_AGENT_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        endpoint = urlsplit(self.base_url)
        if not self.model:
            raise ValueError("Supply the name of a vision-capable model")
        if (endpoint.scheme not in {"http", "https"} or not endpoint.hostname
                or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment):
            raise ValueError("Agent base URL must be an HTTP(S) API base URL without credentials or query")
        self.api_key = os.getenv("RICL_AGENT_API_KEY")
        if self.base_url == DEFAULT_BASE_URL:
            self.api_key = self.api_key or os.getenv("OPENAI_API_KEY")
            if not self.api_key:
                raise ValueError("Set RICL_AGENT_API_KEY or OPENAI_API_KEY for the OpenAI API")

    def configuration(self):
        return {"model": self.model, "base_url": self.base_url,
                "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()}

    def decide(self, packet, picture, history=()):
        valid = packet["valid_choices"]
        if not valid or not set(valid) <= SELECTABLE or ("hold" in valid and valid != ["hold"]):
            raise ValueError(f"Unexpected RICL choices: {valid}")
        if len(valid) == 1:
            reason = ("No weight decoded successfully; hold the current gripper command." if valid == ["hold"]
                      else "Only this weight decoded successfully.")
            return {"choice": valid[0], "reason": reason, "source": "only_valid_choice"}

        context = {"instruction": packet["instruction"], "step": packet["step"], "valid_choices": valid,
                   "first_five_commands": action_summary(packet["candidates"]),
                   "recent_decisions": list(history)[-HISTORY_LENGTH:]}
        user_content = [{"type": "text", "text": json.dumps(context, ensure_ascii=False)},
                        {"type": "image_url", "image_url": {
                            "url": "data:image/png;base64," + base64.b64encode(picture).decode("ascii"),
                        }}]
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_content}]
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        usage = {}
        last_error = "no response"
        for attempt in range(1, 4):
            request = Request(self.base_url + "/chat/completions", headers=headers,
                              data=json.dumps({"model": self.model, "messages": messages}).encode())
            try:
                with urlopen(request, timeout=45) as response:
                    response = json.load(response)
                for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    count = (response.get("usage") or {}).get(name)
                    if isinstance(count, int) and count >= 0:
                        usage[name] = usage.get(name, 0) + count
                decision = json.loads(response["choices"][0]["message"]["content"])
                if set(decision) != {"choice", "reason"} or decision["choice"] not in valid:
                    raise ValueError("response did not select a valid weight")
                reason = decision["reason"].strip()
                if not 0 < len(reason) <= 240 or "\n" in reason:
                    raise ValueError("response needs a short reason")
                return {"choice": decision["choice"], "reason": reason, "source": "vision_model",
                        "model": response.get("model") or self.model, "attempts": attempt, "usage": usage}
            except HTTPError as error:
                error.close()
                if error.code not in (408, 429) and not 500 <= error.code <= 599:
                    raise RuntimeError(f"Vision API returned HTTP {error.code}") from None
                last_error = f"HTTP {error.code}"
            except (URLError, TimeoutError, ConnectionError, HTTPException):
                last_error = "connection or request timeout"
            except (ValueError, AttributeError, TypeError, KeyError, IndexError):
                last_error = "missing or invalid decision JSON"
                user_content[0]["text"] = json.dumps(context, ensure_ascii=False) + (
                    "\nRespond with only the specified two-field JSON and choose from valid_choices."
                )
            if attempt < 3:
                time.sleep(attempt)
        raise RuntimeError(f"Vision agent produced no usable decision after 3 attempts ({last_error})")


def add_agent_arguments(parser, *, required=False):
    parser.add_argument("--agent-model", required=required,
                        help="Vision-capable model for automatic RICL weight selection")
    parser.add_argument("--agent-base-url", help="Chat Completions API base URL (or RICL_AGENT_BASE_URL). "
                        "Use RICL_AGENT_API_KEY for authentication, or OPENAI_API_KEY for the default OpenAI URL.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path, help="Saved step-NNN.json with a neighboring step-NNN.png")
    add_agent_arguments(parser, required=True)
    args = parser.parse_args()
    try:
        agent = WeightAgent(args.agent_model, args.agent_base_url)
        packet = json.loads(args.packet.read_text(encoding="utf-8"))
        print(json.dumps(agent.decide(packet, args.packet.with_suffix(".png").read_bytes()), ensure_ascii=False))
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
