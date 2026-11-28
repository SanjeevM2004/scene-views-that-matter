"""ViCA-322K converter: parsing and end-to-end on a tiny fake export."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from svs_vica import convert_record, parse_mc  # noqa: E402


def rec(video, q, a):
    return {"video": f"arkitscenes/{video}.mp4",
            "conversations": [{"from": "human", "value": "<image>\n" + q}, {"from": "gpt", "value": a}]}


MC = ("Among the chair, stool, and tv_monitor, which is closest to the bed?\nA. chair\nB. stool\nC. tv_monitor\n"
      "Please provide your answer by stating the letter followed by the full option.")


def test_parse_mc_and_convert():
    q, opts = parse_mc(MC)
    assert q == "Among the chair, stool, and tv_monitor, which is closest to the bed?"
    assert opts == ["chair", "stool", "tv_monitor"]
    c = convert_record(rec("1", MC, "C. tv_monitor"), "object_relative_distance", "mc", np.random.default_rng(0))
    assert c["options"][c["answer_idx"]] == "tv_monitor" and c["answer_value"] is None
    assert convert_record(rec("1", MC, "Z. none"), "object_relative_distance", "mc", np.random.default_rng(0)) is None


def test_convert_numeric():
    rng = np.random.default_rng(0)
    c = convert_record(rec("1", "How many sinks?", "2"), "object_count", "count", rng)
    assert c["options"][c["answer_idx"]] == "2" and c["answer_value"] == 2.0 and len(set(c["options"])) == 4
    c = convert_record(rec("1", "Size?", "78"), "object_size_estimation", "cm", rng)
    assert c["options"][c["answer_idx"]] == "78"
    c = convert_record(rec("1", "Area?", "12.72"), "room_size", "m", rng)
    assert c["options"][c["answer_idx"]] == "12.7" and c["answer_value"] == 12.7
    assert convert_record(rec("1", "Dist?", "0.0"), "object_abs_distance", "m", rng) is None
    assert convert_record(rec("1", "Count?", "many"), "object_count", "count", rng) is None


def test_end_to_end(tmp_path):
    man = tmp_path / "m.jsonl"
    man.write_text("".join(json.dumps({"video_id": v, "fold": f}) + "\n"
                           for v, f in [("11", "Training"), ("22", "Training"), ("33", "Validation")]))
    d = tmp_path / "vica"
    d.mkdir()
    files = {"object_count": [rec("11", "How many sinks?", "1"), rec("11", "How many sinks?", "1"),
                              rec("22", "How many chairs?", "3"), rec("33", "How many?", "2"), rec("99", "How?", "2")],
             "object_size_estimation": [rec("11", "Length of sink in cm?", "78")],
             "object_abs_distance": [rec("22", "Meters between sink and toilet?", "1.7")],
             "object_relative_distance": [rec("11", MC, "A. chair")],
             "room_size": [rec("22", "Area in m2?", "12.72")]}
    for k, v in files.items():
        (d / f"{k}.json").write_text(json.dumps(v))
    out = tmp_path / "q.jsonl"
    log = subprocess.run([sys.executable, str(ROOT / "scripts/svs_vica.py"), "--vica-dir", str(d), "--manifest", str(man),
                          "--out", str(out), "--val-frac", "0.5"], capture_output=True, text=True, check=True).stdout
    qs = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(qs) == 6, log                                  # dup, Validation scan, unknown scan dropped
    assert {q["type"] for q in qs} == {"object_counting", "object_size_estimation", "object_abs_distance",
                                       "object_rel_distance", "room_size_estimation"}
    assert {q["scan"] for q in qs} == {0, 1} and {q["split"] for q in qs} == {"train", "val"}
    assert len({q["split"] for q in qs if q["scan"] == 0}) == 1   # a scan never straddles train/val
    assert all(0 <= q["answer_idx"] < len(q["options"]) for q in qs)
