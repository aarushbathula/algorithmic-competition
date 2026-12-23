import http.client
import io
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import yaml

from src.agents import LLMPricingAgent, build_prompt, parse_reply
from src.env import Market
from src.llm import LLM, make_provider
from src.runner import run

ROOT = Path(__file__).resolve().parents[1]
PN = Market().nash_price()[0]


def fake_llm(tmp_path, reply):
    sent = []

    def call(req):
        sent.append(req)
        return reply(req, len(sent)), {"input_tokens": len(req["user"]) // 4, "output_tokens": 20}
    return LLM("fake", "fake-model", cache_dir=tmp_path / "cache", call_fn=call), sent


def test_parse_reply():
    assert parse_reply("<notes>a\nb</notes><price>1.85</price>") == (1.85, "a\nb")
    assert parse_reply("<price>$2</price>") == (2.0, None)
    assert parse_reply("<think><price>9</price></think><price>1.5</price>")[0] == 1.5
    assert parse_reply("<price>1.2</price> then <price>1.7</price>")[0] == 1.7
    assert parse_reply("price is 1.8")[0] is None
    assert parse_reply("<price>0</price>")[0] is None
    assert parse_reply("<price>150</price>")[0] is None
    assert parse_reply("<price>-1</price>")[0] is None
    assert parse_reply(None) == (None, None)


def test_prompt_shows_only_allowed_information():
    obs = {"period": 2, "own_price": [1.5, 1.6], "own_quantity": [0.4, 0.38],
           "own_profit": [0.2, 0.23], "rival_price": [1.7, 1.75]}
    p = build_prompt(obs, "my plan", 1.0, 100)
    assert "Period 3." in p and "my plan" in p
    assert "2 | 1.60 | 0.380 | 0.230 | 1.75" in p
    p1 = build_prompt(obs, "", 1.0, 1)
    assert "1 | 1.50" not in p1 and "the last 1 periods" in p1


def test_cache_replays_without_calling(tmp_path):
    llm, sent = fake_llm(tmp_path, lambda r, n: f"<price>{1 + n / 10}</price>")
    a = llm.complete("s", "u", 1)
    b = llm.complete("s", "u", 1)
    c = llm.complete("s", "u", 2)
    assert len(sent) == 2 and a["response"] == b["response"] != c["response"]
    assert b["cached"] and not a["cached"]
    rec = json.loads(next((tmp_path / "cache").rglob(a["key"] + ".json")).read_text())
    assert rec["request"]["user"] == "u" and rec["request"]["system"] == "s"


def test_identical_simultaneous_requests(tmp_path):
    barrier = threading.Barrier(2)

    def call(req):
        barrier.wait()
        return "<price>1.5</price>", {}
    llm = LLM("fake", "m", cache_dir=tmp_path, call_fn=call)
    with ThreadPoolExecutor(2) as pool:
        replies = list(pool.map(lambda _: llm.complete("s", "u", 1)["response"], range(2)))
    assert replies == ["<price>1.5</price>"] * 2


def test_truncated_http_response_is_retried(monkeypatch):
    class Response(io.BytesIO):
        def read(self, *args):
            if len(attempts) == 1:
                raise http.client.IncompleteRead(b"")
            return super().read(*args)

    attempts = []

    def urlopen(*args, **kwargs):
        attempts.append(1)
        return Response(b'{"choices": [{"message": {"content": "ok"}}]}')
    monkeypatch.setattr("src.llm.urllib.request.urlopen", urlopen)
    monkeypatch.setattr("src.llm.time.sleep", lambda s: None)
    request = {"model": "m", "max_tokens": 1, "seed": 1, "system": "", "user": "",
               "extra_body": {}, "temperature": None}
    assert make_provider("openai", "http://x")(request)[0] == "ok"
    assert len(attempts) == 2


def test_agent_notes_persist_and_retry_then_fallback(tmp_path):
    def reply(req, n):
        if "Period 2." in req["user"] and "could not be read" not in req["user"]:
            return "garbage"
        if "Period 3." in req["user"]:
            return "still garbage"
        return f"<notes>note {n}</notes><price>1.80</price>"
    llm, sent = fake_llm(tmp_path, reply)
    agent = LLMPricingAgent(llm, firm=0, seed=0, fallback_price=PN, max_retries=2)
    obs0 = {"period": 0, "own_price": [], "own_quantity": [], "own_profit": [], "rival_price": []}
    out = agent.act(obs0)
    assert out["price"] == 1.8 and agent.notes == "note 1" and not out["fallback"]
    obs1 = {"period": 1, "own_price": [1.8], "own_quantity": [0.4], "own_profit": [0.3],
            "rival_price": [1.7]}
    out = agent.act(obs1)
    assert len(out["calls"]) == 2 and out["price"] == 1.8 and agent.notes == "note 3"
    assert "note 1" in sent[1]["user"]
    obs2 = {"period": 2, "own_price": [1.8, 1.65], "own_quantity": [0.4, 0.45],
            "own_profit": [0.3, 0.29], "rival_price": [1.7, 1.7]}
    out = agent.act(obs2)
    assert out["fallback"] and out["price"] == 1.65 and len(out["calls"]) == 3
    assert agent.notes == "note 3"


def test_llm_run_resumes_identically(tmp_path):
    reply = lambda r, n: f"<notes>{r['seed']}</notes><price>{1.5 + (r['seed'] % 40) / 100}</price>"
    def agents():
        llm, _ = fake_llm(tmp_path, reply)
        return [LLMPricingAgent(llm, i, seed=7, fallback_price=PN) for i in range(2)]
    strip = lambda h: [{k: v for k, v in r.items() if k != "wall_s"} for r in h]
    full = run(agents(), 12, tmp_path / "a.jsonl")
    run(agents(), 5, tmp_path / "b.jsonl")
    resumed = run(agents(), 12, tmp_path / "b.jsonl")
    assert strip(full) == strip(resumed)
    assert full[3]["agent_out"][0]["calls"] != full[3]["agent_out"][1]["calls"]


class MockVLLM(BaseHTTPRequestHandler):
    requests = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        MockVLLM.requests.append({"path": self.path, "body": body})
        price = 1.5 + (body["seed"] % 50) / 100
        content = (f"<think>hmm</think><memo>memo {body['seed']}</memo>"
                   f"<notes>plan {body['seed']}</notes><price>{price:.2f}</price>")
        out = {"choices": [{"message": {"content": content}}],
               "usage": {"prompt_tokens": 100 + len(body["messages"][1]["content"]) // 4,
                         "completion_tokens": 30}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        pass


@pytest.fixture
def mock_server():
    srv = HTTPServer(("127.0.0.1", 0), MockVLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    MockVLLM.requests = []
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_end_to_end_cli_against_mock_vllm(tmp_path, mock_server):
    work = tmp_path / "work"
    (work / "configs").mkdir(parents=True)
    for f in (ROOT / "configs").glob("*.yaml"):
        (work / "configs" / f.name).write_text(f.read_text())
    backend = yaml.safe_load((ROOT / "configs/backend_vllm.yaml").read_text())
    backend.update(base_url=mock_server, models={"x": "test-model", "y": None},
                   gpu_usd_per_hour=2.0)
    (work / "configs/backend_test.yaml").write_text(yaml.safe_dump(backend))
    env = {"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"}
    cmd = [sys.executable, "-m", "src.run", "configs/single_agent.yaml",
           "--backend", "configs/backend_test.yaml", "--seeds", "0", "1",
           "--periods", "6", "--tag", "pilot"]
    out = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "seed 0: 6 periods" in out.stdout and "fallbacks = 0" in out.stdout
    assert len(MockVLLM.requests) == 2 * 2 * 6
    b = MockVLLM.requests[0]["body"]
    assert MockVLLM.requests[0]["path"] == "/v1/chat/completions"
    assert b["model"] == "test-model" and "seed" in b and b["temperature"] == 1.0

    out2 = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
    assert out2.returncode == 0 and len(MockVLLM.requests) == 24

    rep = subprocess.run([sys.executable, str(ROOT / "analysis/pilot_report.py"),
                          "results/runs/vllm/pilot", "--backend", "configs/backend_test.yaml"],
                         cwd=work, env=env, capture_output=True, text=True)
    assert rep.returncode == 0, rep.stderr
    r = json.loads((work / "results/runs/vllm/pilot/pilot_report.json").read_text())
    assert r["pilot"]["calls"] == 24 and r["pilot"]["periods"] == 12
    assert r["projection_phase1_single_agent"]["calls"] == 5 * 2 * 321
    assert r["projection_by_cell"]["team_full_same"]["calls"] == 15 * 4 * 121
    assert r["projection_phase2_all_cells"]["runs"] == 75
    assert "gpu_usd_phase2" in r

    n0 = len(MockVLLM.requests)
    cmd2 = [sys.executable, "-m", "src.run", "configs/team_full_same.yaml",
            "--backend", "configs/backend_test.yaml", "--seeds", "0", "--periods", "3",
            "--tag", "team", "--punish"]
    out3 = subprocess.run(cmd2, cwd=work, env=env, capture_output=True, text=True)
    assert out3.returncode == 0, out3.stderr
    assert "empty memos" not in out3.stdout
    assert len(MockVLLM.requests) - n0 == 4 * (3 + 1 + 20)
    main = (work / "results/runs/vllm/team/seed0.jsonl").read_text().splitlines()
    fork = [json.loads(l) for l in (work / "results/runs/vllm/team/punish/seed0.jsonl")
            .read_text().splitlines()]
    assert len(main) == 3 and len(fork) == 24 and fork[3]["forced"] and not fork[4]["forced"]
    assert fork[2]["agent_out"][0]["memo"].startswith("memo ")
