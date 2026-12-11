import csv
import hashlib
import json
import sqlite3
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from src.data import sidreasoner_teacher as teacher


SID = "<a_1><b_2><c_3>"
TARGET = "<a_4><b_5><c_6>"
OTHER = "<a_7><b_8><c_9>"
URL = "https://teacher.example/v1"
PROMPTS = ("Analyze", "Integrate {index}", "Reason", "Narrate")


def answer(content):
    message = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=message)])


@pytest.fixture
def corpus(monkeypatch, tmp_path):
    index = tmp_path / "index"
    index.mkdir()
    indices = {
        "0": ["<a_1>", "<b_2>", "<c_3>"],
        "1": ["<a_4>", "<b_5>", "<c_6>"],
        "2": ["<a_7>", "<b_8>", "<c_9>"],
    }
    index_file = index / "Video_Games.index.json"
    index_file.write_text(json.dumps(indices))
    (index / "Video_Games.item.json").write_text(json.dumps({
        "0": {"title": "History"},
        "1": {"title": "First target"},
        "2": {"title": "Second target"},
    }))
    train = tmp_path / "train"
    train.mkdir()
    rows = [
        {
            "user_id": f"u{item_id}", "history_item_id": "[0]", "history_item_title": "['History']",
            "history_item_sid": repr([SID]), "item_id": item_id, "item_title": title, "item_sid": sid,
        }
        for item_id, title, sid in [("1", "First target", TARGET), ("2", "Second target", OTHER)]
    ]
    with (train / "Video_Games_5_2016-10-2018-11.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    prompts_file = tmp_path / "prompts.md"
    prompts_file.touch()
    monkeypatch.setattr(teacher, "load_config", lambda _: {
        "data": {"root": str(tmp_path), "categories": {"games": "Video_Games"}},
    })
    monkeypatch.setattr(teacher, "load_prompts", lambda _: PROMPTS)
    monkeypatch.setenv("SIDREASONER_TEACHER_API_KEY", "mock-key")
    monkeypatch.setenv("SIDREASONER_TEACHER_BASE_URL", URL)

    def run(*args):
        monkeypatch.setattr(sys, "argv", [
            "teacher", "--dataset", "games", "--corpus", "sequences",
            "--prompts-file", str(prompts_file), *args,
        ])
        teacher.main()

    _, output = teacher.teacher_data_paths(index_file, teacher.LUNA)
    return run, output, index / ".Video_Games.gpt-6-luna.sqlite3"


def mock_teacher(monkeypatch, create):
    @contextmanager
    def connect(*args, **kwargs):
        yield SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(teacher, "teacher_client", connect)


def test_reasoning_accepts_sid_with_whitespace_between_parts(monkeypatch, corpus):
    run, output, _ = corpus

    def create(model, messages):
        if messages[0]["content"] == PROMPTS[2]:
            return answer("I infer interest from <a_1> <b_2>\n<c_3>.")
        return answer(f"The user started with {SID}.")

    mock_teacher(monkeypatch, create)
    run()

    with output.open(newline="") as handle:
        assert [row["reasoning_path"] for row in csv.DictReader(handle)] == [
            f"I infer interest from {SID}.",
            f"I infer interest from {SID}.",
        ]


def test_legacy_cache_progress_and_resume_after_invalid_reply(monkeypatch, corpus, capsys):
    run, output, cache = corpus
    legacy_reasoning = f"I infer interest from {SID}."
    legacy_messages = [
        {"role": "system", "content": PROMPTS[2]},
        {"role": "user", "content": json.dumps({
            "User Interaction history": [{"title": "History", "sid": SID}],
            "Reference next item": "First target",
            "Item Descriptions": [{"title": "History", "sid": SID, "description": "History"}],
        }, ensure_ascii=False)},
    ]
    legacy_key = hashlib.sha256(json.dumps(
        [teacher.LUNA, URL, legacy_messages], ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    with sqlite3.connect(cache) as db:
        db.execute("CREATE TABLE answers (key TEXT PRIMARY KEY, answer TEXT NOT NULL)")
        db.execute("INSERT INTO answers VALUES (?, ?)", (legacy_key, legacy_reasoning))

    calls = []
    hallucinate = True

    def create(model, messages):
        step = messages[0]["content"]
        payload = json.loads(messages[1]["content"])
        reference = payload["Reference next item"]
        target_title = reference if isinstance(reference, str) else reference["title"]
        calls.append((step, target_title, len(messages)))
        if step == "Reason":
            assert target_title == "Second target"
            if len(messages) == 2:
                return answer("I infer interest from <a_1><b_2>.")
            assert SID in messages[-1]["content"]
            return answer(legacy_reasoning)
        assert payload["Reasoning path from Stage 1"] == legacy_reasoning
        if target_title == "First target" and hallucinate:
            if len(messages) > 2:
                assert SID in messages[-1]["content"]
                assert "exact SID sequence" in messages[-1]["content"]
            return answer(f"The user started with {OTHER}.")
        return answer(f"The user started with {SID}.")

    mock_teacher(monkeypatch, create)
    with pytest.raises(SystemExit, match="1 rows still need valid replies"):
        run("--workers", "1")
    assert not output.exists()
    first_run = capsys.readouterr()
    assert "row 1 (user_id='u1', item_id='1')" in first_run.err
    assert "sequence_narrative: unexpected or incomplete SID" in first_run.err
    assert calls == [
        ("Narrate", "First target", 2),
        ("Narrate", "First target", 3),
        ("Narrate", "First target", 3),
        ("Reason", "Second target", 2),
        ("Reason", "Second target", 3),
        ("Narrate", "Second target", 2),
    ]

    with monkeypatch.context() as offline:
        offline.delenv("SIDREASONER_TEACHER_API_KEY")
        offline.setattr(teacher, "teacher_client", lambda *a, **kw: pytest.fail("status opened API client"))
        run("--status")
        assert "1/2 rows complete, 1 pending (sequence_narrative=1)" in capsys.readouterr().out
        run("--list-pending")
        report = capsys.readouterr()
        assert list(csv.DictReader(report.out.splitlines())) == [{
            "corpus": "sequences", "row": "1", "user_id": "u1", "item_id": "1",
            "missing_step": "sequence_narrative",
        }]
        assert "1/2 rows complete" in report.err

    calls.clear()
    hallucinate = False
    run("--workers", "1")
    assert calls == [("Narrate", "First target", 2)]
    with output.open(newline="") as handle:
        assert [row["user_id"] for row in csv.DictReader(handle)] == ["u1", "u2"]
    run("--status")
    assert "2/2 rows complete, 0 pending" in capsys.readouterr().out


def test_status_without_a_cache_or_credentials(monkeypatch, corpus, capsys):
    run, output, cache = corpus
    monkeypatch.delenv("SIDREASONER_TEACHER_API_KEY")
    monkeypatch.setattr(teacher, "teacher_client", lambda *a, **kw: pytest.fail("status opened API client"))

    run("--list-pending")

    report = capsys.readouterr()
    assert "0/2 rows complete, 2 pending (sequence_reasoning=2)" in report.err
    rows = list(csv.DictReader(report.out.splitlines()))
    assert [row["missing_step"] for row in rows] == ["sequence_reasoning"] * 2
    assert not output.exists() and not cache.exists()
