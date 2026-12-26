# -*- coding: utf-8 -*-
"""PALIMPSEST EXP 2 — Lion (TrOCR) CER vs N curve (ACA serverless A100).

Base: Riksarkivet/trocr-base-handwritten-hist-swe-2 (public, benchmark CER 19.0%).
Protocol mirrors Exp 1 (same splits/test sets); recipe from proven
retrain/entrypoint_adapt_lion.sh (lr 1e-5, batch 4) + early stop like Exp 1.

Env vars:
  SCRIBE    = scribeA_1702 | scribeB_1702 | scribeC_1713
  N_LINES   = 0 | 100 | 200 | 400 | 600 | 800   (0 = zero-shot eval only)
  SPLIT_URL = SAS url of <scribe>_lion.json ({test,val,train_sets} with {id,text})
  CROPS_URL = SAS url of bench_crops_h128.tgz (jpg named <id>.jpg)
  OUT_BASE  = container SAS base; results PUT under lion/<scribe>/N<NN>/
"""

import json
import os
import random
import subprocess
import sys
import tarfile
import time
import unicodedata
import urllib.request
from collections import Counter

t0 = time.time()
SCRIBE = os.environ["SCRIBE"]
N = int(os.environ["N_LINES"])
OUT_BASE = os.environ["OUT_BASE"]
TAG = f"lion/{SCRIBE}/N{N:03d}"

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


log(f"run {TAG}: pip install...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers==4.41.2", "accelerate", "pillow"], check=True)

import site  # noqa: E402

_usp = site.getusersitepackages()
if _usp not in sys.path:
    sys.path.insert(0, _usp)

log("downloading crops + split...")
urllib.request.urlretrieve(os.environ["CROPS_URL"], "/tmp/crops.tgz")
os.makedirs("/tmp/imgs", exist_ok=True)
with tarfile.open("/tmp/crops.tgz") as t:
    t.extractall("/tmp/imgs")
# crops may extract flat or under a folder; build an index by basename
IMG = {}
for root, _, files in os.walk("/tmp/imgs"):
    for f in files:
        if f.endswith(".jpg"):
            IMG[f[:-4]] = os.path.join(root, f)
urllib.request.urlretrieve(os.environ["SPLIT_URL"], "/tmp/split.json")
split = json.load(open("/tmp/split.json", encoding="utf-8"))
log(f"crops indexed: {len(IMG)}")

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import (TrOCRProcessor,  # noqa: E402
                          VisionEncoderDecoderModel)

assert torch.cuda.is_available(), "GPU nahi mila!"
log(f"torch {torch.__version__} on {torch.cuda.get_device_name(0)}")

MODEL_ID = "Riksarkivet/trocr-base-handwritten-hist-swe-2"
processor = TrOCRProcessor.from_pretrained(MODEL_ID)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID).cuda()
log("Lion loaded")

test = split["test"]
val = split["val"]
train = split["train_sets"][str(N)] if N else []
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


def evaluate(records, tag, save=True):
    model.eval()
    tot_e, tot_c, waccs, preds = 0.0, 0, [], []
    B = 16
    with torch.no_grad():
        for s in range(0, len(records), B):
            chunk = records[s:s + B]
            imgs = [Image.open(IMG[r["id"]]).convert("RGB") for r in chunk]
            pv = processor(imgs, return_tensors="pt").pixel_values.cuda()
            out = model.generate(pv, max_new_tokens=64)
            hyps = processor.batch_decode(out, skip_special_tokens=True)
            for r, hyp in zip(chunk, hyps):
                g = unicodedata.normalize("NFC", r["text"].strip())
                c = cer(hyp, g)
                tot_e += c * len(g)
                tot_c += len(g)
                waccs.append(word_acc(hyp, g))
                preds.append({"id": r["id"], "gt": r["text"], "pred": hyp,
                              "cer": round(c, 4)})
            if s and s % 160 == 0:
                log(f"  {tag}: {s}/{len(records)} (CER {tot_e/tot_c:.3f})")
    mc, mw = tot_e / tot_c, sum(waccs) / len(waccs)
    log(f"== {tag}: CER {mc:.4f}, words% {100*mw:.1f}")
    if save:
        put_blob(f"preds_{tag}.json",
                 json.dumps(preds, ensure_ascii=False, indent=1).encode(),
                 "application/json")
    return mc, mw


if N > 0:
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    # train-to-convergence, early stop patience 2 is the brake
    EPOCHS = max(8, min(24, round(4800 / N)))
    rng = random.Random(0)
    BATCH = 4
    log(f"training: N={N}, epoch cap {EPOCHS}")

    def encode_batch(rows):
        imgs = [Image.open(IMG[r["id"]]).convert("RGB") for r in rows]
        pv = processor(imgs, return_tensors="pt").pixel_values.cuda()
        lab = processor.tokenizer([r["text"] for r in rows],
                                  padding="max_length", max_length=64,
                                  truncation=True, return_tensors="pt"
                                  ).input_ids
        lab[lab == processor.tokenizer.pad_token_id] = -100
        return pv, lab.cuda()

    best_val, best_file, bad = None, None, 0
    for ep in range(EPOCHS):
        order = train[:]
        rng.shuffle(order)
        model.train()
        tot = 0.0
        for s in range(0, len(order), BATCH):
            pv, lab = encode_batch(order[s:s + BATCH])
            out = model(pixel_values=pv, labels=lab)
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            tot += out.loss.item()
        log(f"epoch {ep+1}: loss {tot/max(1,len(order)//BATCH):.4f}")
        vc, _ = evaluate(val, f"val_ep{ep+1}", save=False)
        if best_val is None or vc < best_val - 1e-4:
            best_val, bad = vc, 0
            model.save_pretrained("/tmp/best")
        else:
            bad += 1
            if bad >= 2:
                log(f"early stop after epoch {ep+1} (best val {best_val:.4f})")
                break
    if best_val is not None and os.path.isdir("/tmp/best"):
        model = VisionEncoderDecoderModel.from_pretrained("/tmp/best").cuda()
        log(f"restored best-val model (val CER {best_val:.4f})")

mc, mw = evaluate(test, "test")
res = {"base": "lion-trocr", "scribe": SCRIBE, "n_lines": N,
       "test_cer": round(mc, 4), "test_wordacc": round(mw, 4),
       "test_size": len(test), "minutes": round((time.time() - t0) / 60, 1)}
put_blob("result.json", json.dumps(res, indent=1).encode(),
         "application/json")
log(f"DONE {TAG}: CER {mc:.4f}, words% {100*mw:.1f}")
