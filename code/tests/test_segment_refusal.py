"""Exercise the real HTTP/SSE journal writers with offline Bailian refusal fixtures."""

from contextlib import contextmanager
import gzip
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import go2_codex_tools as codex
import go2_react as react
from craftbench_acceptance import Judge
from craftbench_eval_specs import default_catalog, load_eval_spec
from craftbench_prompts import task_instructions
from go2_sdk2 import Go2SDK2
from pole_codex_agent import CodexAgentConfig
from run_go2 import finish
from segment_audit import audit, audit_episode, read, rows

MODEL = "qwen3.8-flash"
ERROR = {
    "code": "InvalidParameter",
    "message": (
        "<400> InternalError.Algo.InvalidParameter: Repetitive tool calls detected in the "
        "conversation history. The same tool call with identical name and arguments has been "
        "repeated across multiple consecutive rounds. Please modify your request or adjust the "
        "tool call arguments to avoid infinite loops."
    ),
}
SOURCE = "robot.GetFrontVideoFrame()\nrobot.GetFrontVideoFrame()"


def save(path, data):
    path.write_text(json.dumps(data))


def response(i):
    obj = dict(id=f"resp_{i}", model=MODEL, output=[])
    if i == 4:
        return dict(obj, status="failed", error=ERROR)
    call = dict(
        type="function_call",
        name="run_python",
        id=f"fc_{i}",
        call_id=f"call_{i}",
        arguments=json.dumps({"code": SOURCE}),
        status="completed",
    )
    return dict(obj, status="completed", output=[call])


class Camera:
    sim_time_s = 0.48

    def observe(self):
        stream = io.BytesIO()
        Image.new("RGB", (16, 16), (40, 8, 10)).save(stream, "JPEG")
        return {"camera_jpeg": stream.getvalue()}


def execute(source, state, jpeg, invoke):
    if source != SOURCE:
        raise AssertionError("Unexpected model code")
    for _ in range(2):
        invoke("GetFrontVideoFrame", [], {})
    return dict(ok=True, state=state, stdout="", error=None)


def stream(i):
    reply = response(i)
    events = [dict(type="response.created", response=dict(reply, status="queued", output=[], error=None))]
    if reply["output"]:
        events.append(dict(type="response.output_item.done", output_index=0, item=reply["output"][0]))
    else:
        events.append(dict(type="response.in_progress", response=dict(reply, status="in_progress", error=None)))
    events.append(dict(type="response." + reply["status"], response=reply))
    buf = io.BytesIO(b"".join(b"data: " + json.dumps(e).encode() + b"\n" for e in events))
    buf.status = 200
    buf.headers = type("Headers", (), {"get_content_type": lambda self: "text/event-stream"})()
    return buf


def cli(config, sim, stack):
    link = codex._Tools(config, sim, stack)
    items = [
        react._user([dict(type="input_text", text=sim.instructions)]),
        react._user(react._content(sim.initial())),
    ]
    tools = [dict(type="function", name="go2_sim__" + name) for name in ("run_python", "go2_rejected_turn")]
    with patch.object(codex, "HTTPSConnection") as conn:
        conn.return_value.sock = None
        conn.return_value.getresponse.side_effect = [stream(i) for i in range(1, 5)]
        for i in range(1, 5):
            link.model_turn(dict(model=MODEL, stream=True, input=items, tools=tools))
            call = response(i)["output"][0]
            result = link.invoke(dict(name=call["name"], arguments=json.loads(call["arguments"])))
            items.extend(react._exchange(call, result))


class RefusalTest(unittest.TestCase):
    def episode(self, backend):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        d = root / "episodes" / "QA-01"
        d.mkdir(parents=True)
        spec = load_eval_spec(default_catalog(), d.name)
        judge = Judge(spec.acceptance)
        sdk = Go2SDK2(Camera(), None, {"queries": "video"})
        prompt = task_instructions(spec, 100, sdk2=True, tool_steps=True)
        common = dict(
            task=d.name,
            sdk2=sdk,
            output=d,
            max_steps=100,
            submit_answer=judge.answer,
            submit_target_image=None,
            single_submission=True,
        )
        cfg = dict(base_url="https://test.invalid/v1", api_key="test-only", model=MODEL)
        replies = [(200, "application/json", json.dumps(response(i))) for i in range(1, 4)]
        replies.append((400, "application/json", json.dumps(dict(ERROR, request_id="r4"))))
        with (
            patch.dict(
                os.environ,
                GO2_AGENT_MODE="segment",
                GO2_BAILIAN_KEEPALIVE="0",
                GO2_SEGMENT_PROMPT="explicit-v2",
            ),
            patch("segment_tools.execute_segment", execute),
            patch.object(react, "_post", side_effect=replies),
            patch.object(codex, "_run_cli", cli),
        ):
            if backend == "react":
                a = react.run_react_episode(config=react.ReActConfig(**cfg), task_description=prompt, **common)
            else:
                a = codex.run_sdk2_codex(
                    config=CodexAgentConfig(**cfg, bailian_direct=True),
                    description=prompt,
                    **common,
                )
        self.assertEqual((a["status"], a["api_steps"], a["segments"]), ("provider_error", 6, 3))
        save(d / "acceptance.json", spec.acceptance)
        save(d / "qualification.json", spec.evidence)
        save(d / "sdk2_manifest.json", sdk.manifest())
        save(
            root / "deployment.json",
            dict(
                ids=[d.name],
                version=4,
                history_policy="full",
                provider="bailian_" + backend,
                model=MODEL,
                backend=backend,
                seed=42,
                steps=100,
                stream=backend == "codex",
                agent_mode="segment",
                segment_limit=8,
                segment_prompt="explicit-v2",
                turn_budget="robot_calls",
                outer_tool="run_python",
                sdk2_queries="video",
                sdk2_exclude="",
                sdk2_posture=sdk.cfg["posture"],
            ),
        )
        (d / "trajectory.csv").write_text(
            "time_s,x_m,y_m,gravity_z\n" + "".join(f"{i / 50},0,0,-1\n" for i in range(25))
        )
        save(
            d / "result.json",
            dict(
                task="qa",
                task_id=d.name,
                scene=spec.scene_file,
                seed=42,
                agent_interface="sdk2-sim-v1",
                physics_clock=dict(policy_dt_s=0.02),
                agent_mode="segment",
                agent_status="provider_error",
                passed=False,
                physical_outcome_passed=False,
                failure="provider_error",
                terminal_reason="provider_error",
                acceptance=judge.report([]),
                goals_visited=0,
                goal_count=0,
                qa=None,
                agent_steps=6,
                agent_step_cap=100,
                sdk2_query_count=6,
                sdk2_settings=sdk.cfg,
                sim_time_s=0.48,
                distance_travelled_m=0,
                segments=3,
                robot_tool_calls=6,
                robot_tool_errors=0,
                non_robot_steps=0,
                segment_errors=0,
            ),
        )
        return d

    def test_unanswered_request_preserves_budget_and_raw_outcome(self):
        for backend in ("react", "codex"):
            with self.subTest(backend=backend):
                d = self.episode(backend)
                root = d.parents[1]
                before = {f: f.read_bytes() for f in d.rglob("*") if f.is_file()}
                scored = audit_episode(d)
                self.assertEqual((scored["turns"], scored["steps"], scored["calls"]), (3, 6, 6))
                self.assertEqual(scored["raw_terminal_reason"], "provider_error")
                note = scored["adjudication"]
                self.assertEqual((note["rejected_request"], note["step"]), (4, 6))
                self.assertEqual(note["raw_result_sha256"], sha256(before[d / "result.json"]).hexdigest())
                for key in ("rejection_sha256", "prefix_sha256"):
                    self.assertRegex(note[key], "^[a-f0-9]{64}$")
                for rc in (0, 1, 2):
                    row = finish(d, rc)
                    self.assertEqual((row["status"], row["reason"]), ("failed", "provider_refused"))
                self.assertEqual(finish(d, -9)["status"], "incomplete")
                self.assertEqual(audit(root)["checked"], 1)
                self.assertEqual(before, {f: f.read_bytes() for f in d.rglob("*") if f.is_file()})

    def test_replayed_prefix_and_unanswered_live_request(self):
        for backend in ("react", "codex"):
            with self.subTest(backend=backend):
                d = self.episode(backend)
                a = read(d / "agent_result.json")
                save(d / "agent_result.json", dict(a, replayed_responses=2, live_http_requests=2))
                if backend == "react":
                    log = d / "provider_http_requests.jsonl"
                    log.write_bytes(b"".join(log.read_bytes().splitlines(keepends=True)[-2:]))
                save(
                    d / "segment_replay.json",
                    dict(prefix=2, source="1", task=d.name, backend=backend, requests=2),
                )
                with gzip.open(d / "requests.jsonl.gz", "rb") as stream:
                    digests = [json.loads(next(stream))["body_sha256"] for _ in range(2)]
                (d / "segment_replay.jsonl").write_text(
                    "".join(
                        json.dumps(
                            dict(
                                turn=i,
                                source="1",
                                replayed=True,
                                original_sha256=digest,
                                replay_sha256=digest,
                            )
                        )
                        + "\n"
                        for i, digest in enumerate(digests, 1)
                    )
                )
                scored = audit_episode(d)
                self.assertEqual(scored["reason"], "provider_refused")
                self.assertEqual(scored["adjudication"]["rejected_request"], 4)
                self.assertEqual(read(d / "agent_result.json")["replayed_responses"], 2)

    @contextmanager
    def mutate(self, d, filename):
        path = d / filename
        before = path.read_bytes()
        lines = filename.endswith(".jsonl")
        data = rows(path) if lines else read(path)
        yield data
        try:
            if lines:
                path.write_text("".join(json.dumps(r) + "\n" for r in data))
            else:
                save(path, data)
            self.assertEqual(finish(d, 2)["status"], "incomplete", filename)
            self.assertEqual(audit(d, partial=True)["checked"], 0, filename)
        finally:
            path.write_bytes(before)

    def test_unrelated_errors_and_unbound_evidence_are_not_failures(self):
        for backend in ("react", "codex"):
            with self.subTest(backend=backend):
                d = self.episode(backend)
                with self.mutate(d, "agent_result.json") as agent:
                    agent["provider"] = "local_" + backend
                with self.mutate(d, "agent_result.json") as agent:
                    agent["provider_retryable"] = True
                with self.mutate(d, "agent_result.json") as agent:
                    agent["step_cap"] = 6
                with self.mutate(d, "agent_result.json") as agent:
                    agent["history_policy"] = "legacy"
                with self.mutate(d, "result.json") as result:
                    result["passed"] = True
                with self.mutate(d, "segments.jsonl") as seg:
                    seg[-1]["end_step"] += 1
                with self.mutate(d, "model_responses.jsonl") as saved:
                    saved[0]["output"] = []
                with self.mutate(d, "raw_tool_calls.jsonl") as calls:
                    calls.append(dict(calls[-1], turn=4))
                if backend == "react":
                    for status in (401, 429, 503):
                        with self.mutate(d, "raw_provider_responses.jsonl") as records:
                            records[-1]["http_status"] = status
                    with self.mutate(d, "raw_provider_responses.jsonl") as records:
                        records[-1]["response"]["message"] = "Maximum context length exceeded."
                    with self.mutate(d, "raw_provider_responses.jsonl") as records:
                        records[-1]["response"]["output"] = [response(4)]
                    with self.mutate(d, "provider_http_requests.jsonl") as http:
                        http[-1]["body_sha256"] = "0" * 64
                else:
                    with self.mutate(d, "raw_response_events.jsonl") as events:
                        events[-1]["response"]["error"]["code"] = "RateLimit"
                    with self.mutate(d, "raw_response_events.jsonl") as events:
                        events[-2]["type"] = "response.output_text.delta"
                    with self.mutate(d, "agent_result.json") as agent:
                        agent["codex_history_request"]["body_sha256"] = "0" * 64
                    with self.mutate(d, "model_responses.jsonl") as saved:
                        saved[-1]["output"] = [response(3)]


if __name__ == "__main__":
    unittest.main()
