# -*- coding: utf-8 -*-
"""PALIMPSEST EXP 1 — CER vs N curve runner (ACA serverless A100).

Adapted from azure/azure_warmup.py (same pinned deps, same blob I/O).
One job execution = one (SCRIBE, N) point.

Env vars:
  SCRIBE   = scribeA_1702 | scribeB_1702 | scribeC_1713
  N_LINES  = 0 | 100 | 200 | 400 | 600 | 800   (0 = zero-shot eval only)
  DATA_URL = SAS url of <scribe>.zip  (crops/ + lines.jsonl + split.json)
  OUT_BASE = container SAS base, results PUT under <scribe>/N<NN>/
"""

import json
import os
import random
import subprocess
import sys
import time
import unicodedata
import urllib.request
import zipfile
from collections import Counter

t0 = time.time()
SCRIBE = os.environ["SCRIBE"]
N = int(os.environ["N_LINES"])
OUT_BASE = os.environ["OUT_BASE"]
DATA_URL = os.environ["DATA_URL"]
TAG = f"{SCRIBE}/N{N:03d}"

_progress = []


def put_blob(name, data: bytes, ctype="application/octet-stream"):
    base, qs = OUT_BASE.split("?", 1)
    req = urllib.request.Request(f"{base}/{TAG}/{name}?{qs}", data=data,
                                 method="PUT")
    req.add_header("x-ms-blob-type", "BlockBlob")
    req.add_header("Content-Type", ctype)
    urllib.request.urlopen(req, timeout=120).read()


def log(msg):
    m, s = divmod(int(time.time() - t0), 60)
    line = f"[{m:02d}:{s:02d}] {msg}"
    print(line, flush=True)
    _progress.append(line)
    try:
        put_blob("progress.txt", "\n".join(_progress).encode(), "text/plain")
    except Exception:
        pass


log(f"run {TAG}: pip install (pinned)...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers==4.51.3", "accelerate==1.6.0", "peft==0.15.2",
                "bitsandbytes==0.45.5", "qwen-vl-utils==0.0.11"], check=True)

import site  # noqa: E402

_usp = site.getusersitepackages()
if _usp not in sys.path:
    sys.path.insert(0, _usp)

log("downloading data zip...")
urllib.request.urlretrieve(DATA_URL, "/tmp/data.zip")
with zipfile.ZipFile("/tmp/data.zip") as z:
    z.extractall("/tmp/data")
DATA = "/tmp/data"

import torch  # noqa: E402
from peft import (LoraConfig, get_peft_model,  # noqa: E402
                  prepare_model_for_kbit_training)
from qwen_vl_utils import process_vision_info  # noqa: E402
from transformers import (AutoProcessor, BitsAndBytesConfig,  # noqa: E402
                          Qwen2_5_VLForConditionalGeneration)

assert torch.cuda.is_available(), "GPU nahi mila — job config dekho!"
log(f"torch {torch.__version__} on {torch.cuda.get_device_name(0)}")

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
PROMPT = ("Transcribe this single handwritten line of 17th-18th century "
          "Swedish text exactly as written. Output only the transcription, "
          "nothing else.")

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16,
                         bnb_4bit_use_double_quant=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_ID, quantization_config=bnb, device_map="auto",
    torch_dtype=torch.float16)
processor = AutoProcessor.from_pretrained(
    MODEL_ID, min_pixels=128 * 28 * 28, max_pixels=1024 * 28 * 28)
log("model loaded")

lines = {}
with open(os.path.join(DATA, "lines.jsonl"), encoding="utf-8") as f:
    for l in f:
        r = json.loads(l)
        lines[r["line_id"]] = r
split = json.load(open(os.path.join(DATA, "split.json")))

test = [lines[i] for i in split["test"]]
pool = [lines[i] for i in split["train_pool"]]
train = [lines[i] for i in split["train_sets"][str(N)]] if N else []
# val = next 50 pool lines AFTER the largest train prefix we ever use (800)
# -> same val for every N of a scribe, never overlaps any train set or test
VAL_OFFSET = max(int(k) for k in split["train_sets"])
val = pool[VAL_OFFSET:VAL_OFFSET + 50]
log(f"test {len(test)}, train {len(train)}, val {len(val)}")


def cer(pred, gt):
    p = unicodedata.normalize("NFC", pred.strip())
    g = unicodedata.normalize("NFC", gt.strip())
    if not g:
        return 0.0 if not p else 1.0
    prev = list(range(len(g) + 1))
    for i, pc in enumerate(p, 1):
        cur = [i]
        for j, gc in enumerate(g, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (pc != gc)))
        prev = cur
    return prev[-1] / len(g)


def word_acc(pred, gt):
    pw = Counter(unicodedata.normalize("NFC", pred).split())
    gw = Counter(unicodedata.normalize("NFC", gt).split())
    if not gw:
        return 1.0
    return sum(min(pw[w], c) for w, c in gw.items()) / sum(gw.values())


def build_messages(img_path, answer=None):
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": img_path},
        {"type": "text", "text": PROMPT}]}]
    if answer is not None:
        msgs.append({"role": "assistant",
                     "content": [{"type": "text", "text": answer}]})
    return msgs


def transcribe(img_path):
    msgs = build_messages(img_path)
    text = processor.apply_chat_template(msgs, tokenize=False,
                                         add_generation_prompt=True)
    image_inputs, _ = process_vision_info(msgs)
    inputs = processor(text=[text], images=image_inputs,
                       return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
    return processor.batch_decode(out[:, inputs.input_ids.shape[1]:],
                                  skip_special_tokens=True)[0]


def evaluate(records, tag, save=True):
    tot_e, tot_c, waccs, preds = 0.0, 0, [], []
    for i, r in enumerate(records):
        img = os.path.join(DATA, "crops", r["image"])
        try:
            pred = transcribe(img)
        except Exception as e:
            log(f"  !! {r['image']}: {e}")
            pred = ""
        g = unicodedata.normalize("NFC", r["text"].strip())
        c = cer(pred, g)
        tot_e += c * len(g)
        tot_c += len(g)
        waccs.append(word_acc(pred, g))
        preds.append({"line_id": r["line_id"], "gt": r["text"],
                      "pred": pred, "cer": round(c, 4)})
        if (i + 1) % 50 == 0:
            log(f"  {tag}: {i+1}/{len(records)} (CER {tot_e/tot_c:.3f})")
    mc, mw = tot_e / tot_c, sum(waccs) / len(waccs)
    log(f"== {tag}: CER {mc:.4f}, words% {100*mw:.1f}")
    if save:
        put_blob(f"preds_{tag.replace('/','_')}.json",
                 json.dumps(preds, ensure_ascii=False, indent=1).encode(),
                 "application/json")
    return mc, mw


# ---------------- training (skip if N==0) ----------------
if N > 0:
    model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-4)
    # train-to-convergence: generous caps, early stop (patience 2) is the brake
    # N100/200 -> 16 ep, N400 -> 8, N600/800 -> 7 (keeps worst case < 3h timeout)
    EPOCHS = max(7, min(16, round(3200 / N)))
    ACCUM = 8
    rng = random.Random(0)
    log(f"training: N={N}, epochs={EPOCHS} (~{N*EPOCHS} samples)")

    best_val, best_state, bad = None, None, 0
    step = 0
    for ep in range(EPOCHS):
        order = train[:]
        rng.shuffle(order)
        model.train()
        for k, r in enumerate(order):
            msgs = build_messages(os.path.join(DATA, "crops", r["image"]),
                                  r["text"])
            text = processor.apply_chat_template(msgs, tokenize=False)
            image_inputs, _ = process_vision_info(msgs)
            inputs = processor(text=[text], images=image_inputs,
                               return_tensors="pt").to(model.device)
            labels = inputs.input_ids.clone()
            labels[labels == processor.tokenizer.pad_token_id] = -100
            out = model(**inputs, labels=labels)
            (out.loss / ACCUM).backward()
            if (k + 1) % ACCUM == 0:
                opt.step()
                opt.zero_grad()
                step += 1
        # early stop on 50-line val CER (quick, greedy decode)
        model.eval()
        vc, _ = evaluate(val, f"val_ep{ep+1}", save=False)
        if best_val is None or vc < best_val - 1e-4:
            best_val, bad = vc, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()
                          if "lora" in k.lower()}
        else:
            bad += 1
            if bad >= 2:
                log(f"early stop after epoch {ep+1} (best val {best_val:.4f})")
                break
    if best_state:
        missing = model.load_state_dict(best_state, strict=False)
        log(f"restored best-val adapters (val CER {best_val:.4f})")
    model.eval()

# ---------------- final test eval ----------------
mc, mw = evaluate(test, "test")

res = {"scribe": SCRIBE, "n_lines": N, "test_cer": round(mc, 4),
       "test_wordacc": round(mw, 4), "test_size": len(test),
       "minutes": round((time.time() - t0) / 60, 1)}
put_blob("result.json", json.dumps(res, indent=1).encode(),
         "application/json")
if N > 0:
    try:
        model.save_pretrained("/tmp/adapter")
        import shutil
        shutil.make_archive("/tmp/adapter", "zip", "/tmp/adapter")
        put_blob("adapter.zip", open("/tmp/adapter.zip", "rb").read())
        log("adapter saved to blob")
    except Exception as e:
        log(f"adapter save failed (non-fatal): {e}")
log(f"DONE {TAG}: CER {mc:.4f}, words% {100*mw:.1f}")
