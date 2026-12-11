import copy
import json
import sys

import httpx
import pytest

from src.data import sidreasoner_teacher as teacher

openai = pytest.importorskip("openai")


@pytest.fixture
def gateway(monkeypatch):
    client = openai.OpenAI
    requests = []

    def respond(request):
        requests.append(request)
        if request.headers["Authorization"] != "Bearer sk-test-model-key":
            return httpx.Response(
                401,
                json={"error": {"code": "", "message": "Invalid token", "type": "new_api_error"}},
            )
        content = json.loads(request.content)["messages"][0]["content"]
        if content.startswith("Analyze"):
            answer = json.dumps(dict.fromkeys(teacher.ANALYSIS_KEYS, "example"))
        else:
            answer = "<a_1><b_2><c_3> is useful."
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": answer}}]},
        )

    def connect(**kwargs):
        return client(http_client=httpx.Client(transport=httpx.MockTransport(respond)), **kwargs)

    monkeypatch.setattr(openai, "OpenAI", connect)
    monkeypatch.setenv("SIDREASONER_TEACHER_BASE_URL", "https://teacher.example/v1")
    return requests


def test_generation_sends_one_bearer_prefix(monkeypatch, tmp_path, gateway):
    cfg = copy.deepcopy(teacher.load_config("sidreasoner"))
    cfg["data"]["root"] = str(tmp_path)
    monkeypatch.setattr(teacher, "load_config", lambda _: cfg)
    monkeypatch.setenv("SIDREASONER_TEACHER_API_KEY", "Bearer sk-test-model-key")

    index = tmp_path / "index"
    index.mkdir()
    (index / "Video_Games.index.json").write_text('{"0":["<a_1>","<b_2>","<c_3>"]}')
    (index / "Video_Games.item.json").write_text('{"0":{"title":"Example"}}')
    prompts = tmp_path / "prompts.md"
    prompts.touch()
    monkeypatch.setattr(teacher, "load_prompts", lambda _: ("Analyze", "Integrate", "", ""))
    monkeypatch.setattr(sys, "argv", [
        "teacher", "--dataset", "games", "--corpus", "items", "--prompts-file", str(prompts),
    ])

    teacher.main()

    assert len(gateway) == 2
    assert all(request.url.path == "/v1/chat/completions" for request in gateway)
    assert len(list(index.glob("*.gpt-6-luna.*.json"))) == 1


@pytest.mark.parametrize("accepted", [True, False])
def test_api_check_reports_gateway_without_printing_key(monkeypatch, gateway, capsys, accepted):
    token = "sk-test-model-key" if accepted else "sk-wrong-model-key"
    monkeypatch.setenv("SIDREASONER_TEACHER_API_KEY", f"  {token}  ")
    monkeypatch.setattr(sys, "argv", ["teacher", "--check-api"])

    if accepted:
        teacher.main()
        message = capsys.readouterr().out
        assert "gpt-6-luna" in message
    else:
        with pytest.raises(SystemExit) as caught:
            teacher.main()
        message = str(caught.value)
        assert "HTTP 401" in message
        assert "teacher.example" in message
        assert "SIDREASONER_TEACHER_BASE_URL" in message

    assert len(gateway) == 1
    assert token not in message
