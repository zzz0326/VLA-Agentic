"""Check vision decisions and preserve the weight actually sent to the simulator."""

import base64
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from ricl_weight_agent import ACTION_LABELS, WeightAgent
from run_ricl_visual_supervision import DECISION_PREFIX, FINISHED_PREFIX, relay_worker


PICTURE = b"fixture image"


def decision_packet(step=0):
    candidates = {label: {"valid": True, "actions": [[0.2, 0, -0.3, 0, 0, 0, -1]] * 10}
                  for label in ACTION_LABELS}
    candidates["quarter_root"] = {"valid": False, "actions": None}
    return {"state": 22, "step": step, "instruction": "Pick up the salad dressing bottle.",
            "valid_choices": ["original", "square_root"], "candidates": candidates}


def reply(label):
    decision = {"choice": label, "reason": "Open approach follows the cap."}
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(decision)}}],
                                 "usage": {"total_tokens": 100}}).encode())


class WeightAgentTests(unittest.TestCase):
    @patch("ricl_weight_agent.time.sleep")
    @patch("ricl_weight_agent.urlopen")
    def test_retries_an_invalid_weight_and_keeps_token_usage(self, connect, _):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "unused-for-custom-endpoint"}, clear=True):
            agent = WeightAgent("vision-test", "http://localhost:9000/v1")
        connect.side_effect = [reply("quarter_root"), reply("square_root")]
        choice = agent.decide(decision_packet(10), PICTURE, [{"step": 0, "choice": "original", "reason": "Aligned."}])
        self.assertEqual(choice["choice"], "square_root")
        self.assertEqual(choice["attempts"], 2)
        self.assertEqual(choice["usage"], {"total_tokens": 200})
        request = connect.call_args_list[0].args[0]
        self.assertFalse(request.has_header("Authorization"))
        content = json.loads(request.data)["messages"][1]["content"]
        context = json.loads(content[0]["text"])
        self.assertEqual(context["first_five_commands"]["example"]["xyz_sum"], [1.0, 0, -1.5])
        self.assertEqual(context["recent_decisions"][0]["choice"], "original")
        self.assertEqual(content[1]["image_url"]["url"].split(",", 1)[1], base64.b64encode(PICTURE).decode())

    @patch("ricl_weight_agent.urlopen")
    def test_only_one_decoded_choice_needs_no_model_call(self, connect):
        agent = WeightAgent("vision-test", "http://localhost:9000/v1")
        packet = decision_packet()
        for label in ("original", "hold"):
            packet["valid_choices"] = [label]
            choice = agent.decide(packet, PICTURE)
            self.assertEqual((choice["choice"], choice["source"]), (label, "only_valid_choice"))
        connect.assert_not_called()

    def test_relay_reuses_a_saved_choice_and_records_executed_metadata(self):
        agent = Mock(spec=WeightAgent)
        agent.configuration.return_value = {"model": "vision-test"}
        first_choice = {"choice": "square_root", "reason": "Aligned.", "source": "vision_model"}
        second_choice = {"choice": "original", "reason": "Hold while lifting.", "source": "vision_model",
                         "usage": {"total_tokens": 100}}
        agent.decide.return_value = second_choice

        def worker_output(sent):
            for step in (0, 10):
                packet = {**decision_packet(step), "image": base64.b64encode(PICTURE).decode()}
                yield DECISION_PREFIX + json.dumps(packet)
            yield FINISHED_PREFIX + json.dumps({"state": 22, "success": True, "control_steps": 15,
                                                "decisions": [json.loads(line) for line in sent.getvalue().splitlines()]})

        with TemporaryDirectory() as output:
            root = Path(output)
            directory = root / "state-22"
            directory.mkdir()
            (directory / "step-000.json").write_text(json.dumps(decision_packet()), encoding="utf-8")
            (directory / "step-000.png").write_bytes(PICTURE)
            (directory / "choice-000.json").write_text(json.dumps(first_choice), encoding="utf-8")
            with patch("run_ricl_visual_supervision.subprocess.Popen") as connect:
                worker = connect.return_value.__enter__.return_value
                worker.wait.return_value = worker.poll.return_value = 0
                worker.stdin = io.StringIO()
                worker.stdout = worker_output(worker.stdin)
                relay_worker(root, "test", "test", expected_states=[22], agent=agent)
            agent.decide.assert_called_once_with(decision_packet(10), PICTURE,
                                                 [{"step": 0, "choice": "square_root", "reason": "Aligned."}])
            result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
            self.assertEqual([step["choice"] for step in result["decisions"]], ["square_root", "original"])
            self.assertEqual(result["decisions"][1]["agent"]["usage"], {"total_tokens": 100})
            self.assertEqual(result["supervisor"], {"model": "vision-test"})


if __name__ == "__main__":
    unittest.main()
