"""Training code (training/qlora.py, training/student.py): the student prompt is the teacher's prompt, unchanged,
and a training example is the inference prompt plus the teacher rewrite, with the loss on the rewrite only.

The tokenizer test uses the students' tokenizers from the local Hugging Face cache (no download); it is skipped
for a model that is not cached. No model weights are loaded.
"""
import hashlib
import json
import sys

import pytest

from tlqr import paths

sys.path.insert(0, str(paths.ROOT / "training"))
import qlora  # noqa: E402
import student  # noqa: E402


def manifest_sha(path: str) -> str:
    files = json.loads((paths.DATA / "train" / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
    return next(f["sha256"] for f in files if f["path"] == path)


def test_student_prompt_is_the_teacher_prompt():
    assert hashlib.sha256(student.SYSTEM.encode("utf-8")).hexdigest() == manifest_sha(
        "data/prompts/teacher_rewrite_system.txt")
    assert student.SYSTEM.startswith("Görevin, kullanıcının kişisel verilerin korunmasıyla ilgili sorusunu")
    assert student.SYSTEM.endswith("yalnızca yeniden yazılmış sorguyu döndür.")


def test_messages_and_normalize():
    assert student.messages("soru?") == [{"role": "system", "content": student.SYSTEM},
                                         {"role": "user", "content": "soru?"}]
    assert student.normalize("  yeniden\n yazılmış   sorgu ") == "yeniden yazılmış sorgu"


def test_splits():
    assert (len(qlora.load_pairs("train")), len(qlora.load_pairs("val"))) == (966, 52)
    assert (len(qlora.load_pairs("train", qlora.PAIRS_V2)), len(qlora.load_pairs("val", qlora.PAIRS_V2))) == (1284, 63)


def test_train_records_match_the_pairs():
    for name, pairs, n_train, n_val in (("qlora_v1_llama3.1-8b", "pairs_v1", 966, 52),
                                        ("qlora_v2_llama3.1-8b", "pairs_v2", 1284, 63)):
        rec = json.loads((paths.ROOT / f"training/records/train_record_{name}.json").read_text(encoding="utf-8"))
        assert rec["config"] == qlora.CONFIG
        assert (rec["train_n"], rec["val_n"]) == (n_train, n_val)
        assert rec.get("pairs", "pairs_v1.jsonl") == f"{pairs}.jsonl"


@pytest.mark.parametrize("name", list(student.MODELS))
def test_encode_learns_only_the_rewrite(name):
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(student.MODELS[name], local_files_only=True)
    except OSError:
        pytest.skip(f"{name} tokenizer not in the local cache")
    pair = qlora.load_pairs("train")[0]
    ex = qlora.encode(tok, pair["question"], pair["rewrite"], qlora.CONFIG["max_len"])
    prompt = tok.apply_chat_template(student.messages(pair["question"]), add_generation_prompt=True,
                                     return_dict=True)["input_ids"]
    assert ex["input_ids"][:len(prompt)] == prompt
    assert ex["labels"][:len(prompt)] == [-100] * len(prompt)
    learned = ex["input_ids"][len(prompt):]
    assert ex["labels"][len(prompt):] == learned
    assert learned[-1] in student.stop_ids(tok)
    assert tok.decode(learned[:-1]).strip() == pair["rewrite"]
