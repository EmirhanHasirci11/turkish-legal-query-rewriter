"""DPO on top of the student v2 adapter (docs/dpo_rule.md). Used by notebooks/dpo.ipynb.

The policy starts as v2 and the reference is v2: its log-probabilities are computed once, before the first step. Same
4-bit NF4 base, prompt encoding and collation as training/qlora.py. Loss: -log sigmoid(beta * ((chosen - rejected) of the
policy - (chosen - rejected) of the reference)), with log-probabilities summed over the rewrite tokens. LoRA dropout is off.
A checkpoint is written after every epoch; a rerun continues after the last finished epoch.
"""
import json
import math
import random
import time
from pathlib import Path

import qlora
import student

CONFIG = {"beta": 0.1, "lr": 5e-5, "epochs": 3, "seed": 42, "batch_pairs": 8, "micro_pairs": 4, "warmup_ratio": 0.03,
          "max_len": 640, "max_grad_norm": 1.0}


def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta: float):
    """Per-pair loss from summed log-probabilities (tensors)."""
    import torch.nn.functional as F
    return -F.logsigmoid(beta * ((chosen - rejected) - (ref_chosen - ref_rejected)))


def sum_logps(model, batch: list[dict], pad_id: int):
    """Summed log-probability of the rewrite tokens of every encoded example."""
    import torch
    ids, labels, mask = qlora.collate(batch, pad_id)
    start = min(next(i for i, x in enumerate(b["labels"]) if x != -100) for b in batch) - 1
    keep = ids.shape[1] - start    # only the positions that predict a rewrite token need logits
    dev = next(model.parameters()).device
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        logits = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), logits_to_keep=keep).logits
    target = labels[:, start + 1:].to(dev)
    logp = torch.log_softmax(logits[:, :-1].float(), -1)
    return (logp.gather(-1, target.clamp(min=0).unsqueeze(-1)).squeeze(-1) * (target != -100)).sum(-1)


def train(hf_id: str, v2_dir: Path, pairs: list[dict], out_dir: Path, token=None, cfg: dict = CONFIG, log=print,
          four_bit: bool = True, small_gpu: bool = False) -> dict:
    """small_gpu: keep the frozen embedding and output matrices in bf16 instead of float32 (saves about 2 GB)."""
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / "train_record.json"
    record = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else None
    if record and record["config"] != cfg:
        raise ValueError("the checkpoint was made with another configuration")
    done = record["epochs_done"] if record else 0
    if done >= cfg["epochs"]:
        log("DPO already trained, skipped")
        return record

    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(hf_id, token=token)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else student.stop_ids(tok)[0]
    data = [{s: qlora.encode(tok, p["question"], p[s], cfg["max_len"]) for s in ("chosen", "rejected")} for p in pairs]
    kw = {"dtype": torch.bfloat16, "device_map": "cuda", "token": token}
    if four_bit:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(hf_id, **kw)
    if small_gpu:
        for p in base.parameters():
            p.requires_grad = False
            if p.ndim == 1:    # the norms in float32, as prepare_model_for_kbit_training does
                p.data = p.data.float()
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                               gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(base, str(v2_dir), is_trainable=True)
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    params = [p for p in model.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in params)
    micro = cfg["micro_pairs"]

    def pair_logps(items):
        lp = sum_logps(model, [d["chosen"] for d in items] + [d["rejected"] for d in items], pad_id)
        return lp[:len(items)], lp[len(items):]

    def with_smaller_batches(fn, items):
        """fn(list of micro-batches); after an out-of-memory error, again from the start with half the micro-batch."""
        nonlocal micro
        while True:
            try:
                return fn([items[i:i + micro] for i in range(0, len(items), micro)])
            except torch.cuda.OutOfMemoryError:
                if micro == 1:
                    raise
            micro //= 2
            for p in params:
                p.grad = None
            torch.cuda.empty_cache()
            log(f"out of memory: micro-batch is now {micro} pairs")

    # reference = v2, always computed from the v2 adapter (also when resuming)
    ref_path = out_dir / "reference_logps.json"
    if ref_path.exists():
        ref = json.loads(ref_path.read_text())
    else:
        def ref_logps(batches):
            out = []
            with torch.no_grad():
                for b in batches:
                    c, r = pair_logps(b)
                    out += list(zip(c.tolist(), r.tolist()))
            return out
        model.eval()
        ref = with_smaller_batches(ref_logps, data)
        ref_path.write_text(json.dumps(ref))
    if len(ref) != len(data):
        raise ValueError("reference_logps.json belongs to other pairs")
    items = [{**d, "ref": r} for d, r in zip(data, ref)]

    opt = torch.optim.AdamW(params, lr=cfg["lr"])
    per_epoch = math.ceil(len(items) / cfg["batch_pairs"])
    total = per_epoch * cfg["epochs"]
    sched = get_cosine_schedule_with_warmup(opt, math.ceil(cfg["warmup_ratio"] * total), total)
    if done:
        state = torch.load(out_dir / f"epoch{done}/state.pt", map_location="cpu", weights_only=True)
        own = dict(model.named_parameters())
        with torch.no_grad():
            for n, v in state["params"].items():
                own[n].copy_(v.to(own[n].device))
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        log(f"continuing after epoch {done}")
    record = record or {"hf_id": hf_id, "config": cfg, "pairs": len(pairs), "steps": total, "trainable_params": trainable,
                        "epochs_done": 0, "loss": [], "accuracy": [], "margin": [], "epoch_min": []}
    torch.cuda.reset_peak_memory_stats()
    model.train()
    for epoch in range(done, cfg["epochs"]):
        t0 = time.time()
        order = list(range(len(items)))
        random.Random(cfg["seed"] + epoch).shuffle(order)
        for s in range(per_epoch):
            batch = [items[i] for i in order[s * cfg["batch_pairs"]:(s + 1) * cfg["batch_pairs"]]]

            def step(batches):
                loss_sum, margins = 0.0, []
                for b in batches:
                    c, r = pair_logps(b)
                    rc, rr = (torch.tensor([x["ref"][j] for x in b], device=c.device) for j in (0, 1))
                    loss = dpo_loss(c, r, rc, rr, cfg["beta"]).sum() / len(batch)
                    loss.backward()
                    loss_sum += loss.item()
                    margins += ((c - r) - (rc - rr)).detach().tolist()
                return loss_sum, margins
            loss, margins = with_smaller_batches(step, batch)
            if not math.isfinite(loss):
                raise RuntimeError(f"loss is {loss}")
            torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            record["loss"].append(round(loss, 4))
            record["margin"].append(round(sum(margins) / len(margins), 3))
            record["accuracy"].append(round(sum(m > 0 for m in margins) / len(margins), 3))
            if (s + 1) % 10 == 0 or s + 1 == per_epoch:
                log(f"epoch {epoch + 1} step {s + 1}/{per_epoch} loss {loss:.4f} margin {record['margin'][-1]:.2f} "
                    f"{(time.time() - t0) / 60:.1f} min")
        d = out_dir / f"epoch{epoch + 1}"
        model.save_pretrained(d)
        torch.save({"params": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                    "opt": opt.state_dict(), "sched": sched.state_dict()}, d / "state.pt")
        record["epoch_min"].append(round((time.time() - t0) / 60, 2))
        record.update({"epochs_done": epoch + 1, "micro_pairs_used": micro,
                       "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
        rec_path.write_text(json.dumps(record, indent=2), encoding="utf-8")    # last: marks the epoch as finished
        log(f"epoch {epoch + 1} saved")
    del model, base, opt
    torch.cuda.empty_cache()
    return record
