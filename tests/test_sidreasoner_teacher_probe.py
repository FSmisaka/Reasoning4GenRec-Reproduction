import csv
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, models

from src.data import sidreasoner_teacher as teacher
from src.data import sidreasoner_teacher_probe as probe


A = "<a_1><b_2><c_3>"
B = "<a_4><b_5><c_6>"


def test_metrics_and_repeated_target():
    tok = Tokenizer(models.WordLevel({"?": 0}, unk_token="?"))
    tok.add_tokens(["<a_1>", "<b_2>", "<c_3>"])
    row = {"history_item_sid": repr([A, A, B]), "item_sid": A}

    def score(field, text):
        return probe.metrics(field, text, row, tok)

    assert score(probe.P3, A)["tokens"] == 3
    r = score(probe.P3, f"I see an interest in {A}.\n\nAlso {B}.")
    assert r["i_see"] and r["multi_paragraph"] and r["sid_in_last"]
    assert not r["sids_only_in_last"] and r["history_coverage"] == 1
    assert score(probe.P3, f"Games. Hardware {A}.")["sids_only_in_last"]
    assert score(probe.P3, "I seek games.")["no_sid"]
    assert not score(probe.P3, "I seek games.")["i_see"]
    assert score(probe.P3, "two <a_...> entries")["malformed_sid"]
    assert not score(probe.P4, f"{A}, {B}. {A}")["ordered_history"]
    assert not score(probe.P4, f"{A}, {A}, {B}.")["target_after_history"]
    assert score(probe.P4, f"{A}, {A}, {B}. Then {A}.")["target_after_history"]
    assert score(probe.P4, f"{A}, {A}, {B}. Then {A}.")["target_at_end"]
    assert not score(probe.P4, f"{A}, {A}, {B}. {A} fits.")["target_at_end"]


def test_second_paragraph_and_budget():
    tok = Tokenizer(models.WordLevel({"?": 0}, unk_token="?"))
    tok.add_tokens(["<think>", "</think>"])
    row = {"history_item_sid": repr([A]), "item_sid": B, "history_item_title": "['Game Name']"}
    pairs = []
    for text in ["Game name.\n\nTaken together, these choices matter.", "Other.\n\nTaken together, this fits.", "Only one."]:
        limit = len(tok.encode(f"<think>\n{text}\n</think>").ids)
        assert probe.metrics(probe.P3, text, row, tok, limit - 1)["over_think_budget"]
        scored = probe.metrics(probe.P3, text, row, tok, limit)
        pairs.append({"metrics": {"v": {probe.P3: scored}}, "outputs": {"v": {probe.P3: text}}})
    stats = probe.summarize(pairs, probe.P3, "v")
    assert stats["second_opening"] == "taken together"
    assert stats["second_opening_rate"] == 2/3
    assert stats["history_title_match"] == 1/3
    assert not stats["over_think_budget"]


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    data = tmp_path / "data"
    index = data / "index"
    index.mkdir(parents=True)
    (data / "train").mkdir()
    idx = index / "Video_Games.index.json"
    idx.write_text(json.dumps({"0": ["<a_1>", "<b_2>", "<c_3>"], "1": ["<a_4>", "<b_5>", "<c_6>"]}))
    (index / "Video_Games.item.json").write_text('{"0":{"title":"Game"}}')
    train = data / "train/Video_Games_5_2016-10-2018-11.csv"
    for label in ("train", "official", teacher.LUNA):
        path = train if label == "train" else teacher.teacher_data_paths(idx, label)[1]
        with path.open("w", newline="") as stream:
            for i, n in enumerate([1, 2, 5, 8] * 3):
                row = dict(user_id=str(i), history_item_sid=repr([A] * n),
                           history_item_id=repr([0] * n), history_item_title=repr(["Game"] * n),
                           item_id="1", item_sid=B, item_title=f"Next {i}")
                if label != "train":
                    row.update(reasoning_path=f"{label} {A}.", integrated_narrative=A*n+B)
                if not i:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
    tok = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"?": 0}, unk_token="?")).save(str(tok))
    monkeypatch.setattr(probe, "load_config", lambda _: {
        "data": {"root": str(data), "categories": {"games": "Video_Games"}}, "model": {},
    })
    monkeypatch.setenv("SIDREASONER_TEACHER_API_KEY", "test")
    monkeypatch.setenv("SIDREASONER_TEACHER_BASE_URL", "https://example.invalid/v1")
    calls = []

    def create(model, messages):
        prompt = messages[0]["content"]
        payload = json.loads(messages[1]["content"])
        calls.append((prompt, payload))
        if prompt == "p4":
            text = A * len(payload["User interaction history"]) + B
        elif prompt == "bad":
            text = B
        else:
            text = f"{prompt} {A}."
        choice = SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")
        return SimpleNamespace(choices=[choice])

    @contextmanager
    def client(url, key, max_retries):
        assert max_retries == 0
        yield SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(teacher, "teacher_client", client)
    output = tmp_path / "results"

    def run(p3=None, p4=None, n=4):
        args = ["--samples", str(n), "--output", str(output), "--tokenizer", str(tok)]
        if p3 or p4:
            args.append("--generate")
        for flag, text in (("--prompt3", p3), ("--prompt4", p4)):
            if text:
                path = tmp_path / (flag + ".txt")
                path.write_text(text)
                args.extend([flag, str(path)])
        probe.main(args)
        for path in output.rglob("summary.json"):
            report = json.loads(path.read_text())
            meta = report["run"]
            if (meta["prompt3"], meta["prompt4"], len(meta["rows"])) == (p3, p4, n):
                return report
        pytest.fail("missing probe report")

    return run, calls, output


def test_paired_sampling_chaining_and_cache(experiment):
    run, calls, _ = experiment
    baseline = run()
    assert not calls
    for bucket in probe.BUCKETS:
        assert baseline["metrics"][probe.P3][bucket]["official"]["n"] == 1
    assert run(n=8)["run"]["rows"][:4] == baseline["run"]["rows"]
    assert run("p3")["run"]["api_calls"] == 4
    result = run("p3", "p4")
    assert result["run"]["cache_hits"] == 4
    assert result["run"]["rows"] == baseline["run"]["rows"]
    assert all(p["Reasoning path from Stage 1"] == f"p3 {A}." for _, p in calls[4:])
    assert len(calls) == 8
    assert run("p3", "p4")["run"]["api_calls"] == 0
    assert run(p4="p4")["run"]["api_calls"] == 4
    assert all(p["Reasoning path from Stage 1"] == f"{teacher.LUNA} {A}." for _, p in calls[8:])
    assert run("changed", "p4")["run"]["api_calls"] == 8


def test_invalid_first_reply_preserved_without_retry_or_downstream_call(experiment):
    run, calls, output = experiment
    with pytest.raises(SystemExit, match="未通过"):
        run("bad", "p4")
    assert len(calls) == 4
    report = json.loads(next(output.rglob("summary.json")).read_text())["metrics"]
    assert report[probe.P3]["all"]["candidate"]["target_outside_history"] == 1
    assert report[probe.P4]["matched"] == 0
    assert report[probe.P3]["failed_or_skipped"] == 4
    assert all(json.loads(line)["outputs"]["candidate"] == {probe.P3: B}
               for line in next(output.rglob("samples.jsonl")).read_text().splitlines())


def test_official_alternate_sids_only_affect_scoring(experiment, tmp_path):
    run, calls, _ = experiment
    path = tmp_path / "data/index/Video_Games.integrated_narrative.csv"
    path.write_text(path.read_text().replace(A, "<a_9><b_9><c_9>"))
    report = run()
    assert report["metrics"][probe.P3]["all"]["official"]["history_coverage"] == 1
    assert report["metrics"][probe.P4]["all"]["official"]["ordered_history"] == 1
    path.write_text(path.read_text().replace("Next ", "Wrong "))
    with pytest.raises(ValueError, match="不一致"):
        run("changed")
    assert not calls
