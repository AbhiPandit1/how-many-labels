# -*- coding: utf-8 -*-
"""ZEBRAFISH EXP — Dice vs N-annotated-frames curve + confidence (ACA A100).

Data: PRIZM training set (figshare 32109697): 300x300 grayscale heart frames
+ 3-class masks (0 background, 2/4 chambers). Fish-disjoint splits.
Mirrors the HTR curve protocol (nested N, early stop, held-out test).

Env vars:
  N_LINES   = 50|100|200|400|800   (annotated frames for fine-tuning)
  DATA_URL  = SAS url of training_dataset.zip (flat jpg + mask png)
  SPLIT_URL = SAS url of zebra_splits.json
  OUT_BASE  = container SAS base; results PUT under zebra/N<NNN>/
"""

import json
import os
import random
import subprocess
import sys
import time
import urllib.request
import zipfile

t0 = time.time()
N = int(os.environ["N_LINES"])
OUT_BASE = os.environ["OUT_BASE"]
TAG = f"zebra_demo/N{N:03d}"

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


log(f"run {TAG}: pip install torchvision...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "torchvision==0.19.1", "pillow", "numpy"], check=True)
import site  # noqa: E402

_usp = site.getusersitepackages()
if _usp not in sys.path:
    sys.path.insert(0, _usp)

log("downloading data...")
urllib.request.urlretrieve(os.environ["DATA_URL"], "/tmp/data.zip")
with zipfile.ZipFile("/tmp/data.zip") as z:
    z.extractall("/tmp/d")
# flat folder may be /tmp/d or /tmp/d/training
ROOT = "/tmp/d/training" if os.path.isdir("/tmp/d/training") else "/tmp/d"
urllib.request.urlretrieve(os.environ["SPLIT_URL"], "/tmp/split.json")
split = json.load(open("/tmp/split.json"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision.models.segmentation import (deeplabv3_resnet50)  # noqa: E402

assert torch.cuda.is_available(), "GPU nahi mila!"
log(f"torch {torch.__version__} on {torch.cuda.get_device_name(0)}")

CLS = {0: 0, 2: 1, 4: 2}  # mask value -> class index


def load_pair(name):
    img = np.array(Image.open(os.path.join(ROOT, name)).convert("L"),
                   dtype=np.float32) / 255.0
    m = np.array(Image.open(os.path.join(
        ROOT, name[:-4] + "_Simple Segmentation.png")))
    lab = np.zeros_like(m, dtype=np.int64)
    for k, v in CLS.items():
        lab[m == k] = v
    x = torch.from_numpy(img)[None].repeat(3, 1, 1)  # 3ch
    return x, torch.from_numpy(lab)


def batches(names, bs, shuffle=False, rng=None):
    order = names[:]
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), bs):
        chunk = order[i:i + bs]
        xs, ys = zip(*(load_pair(n) for n in chunk))
        yield torch.stack(xs).cuda(), torch.stack(ys).cuda(), chunk


def dice_per_image(logits, target, eps=1e-6):
    """mean Dice over the 2 chamber classes, per image."""
    pred = logits.argmax(1)
    out = []
    for b in range(pred.shape[0]):
        ds = []
        for c in (1, 2):
            p = (pred[b] == c)
            t = (target[b] == c)
            inter = (p & t).sum().item()
            denom = p.sum().item() + t.sum().item()
            if denom == 0:
                continue  # class absent in both -> skip
            ds.append(2 * inter / (denom + eps))
        out.append(sum(ds) / len(ds) if ds else 1.0)
    return out


def frame_conf(logits):
    """confidence = negative mean pixel entropy (higher = more confident)."""
    prob = F.softmax(logits, dim=1)
    ent = -(prob * (prob + 1e-9).log()).sum(1)  # [B,H,W]
    return (-ent.mean(dim=(1, 2))).tolist()


model = deeplabv3_resnet50(weights=None,
                           weights_backbone="IMAGENET1K_V2",
                           num_classes=3).cuda()
train = split["train_sets"][str(N)]
val = split["val"]
test = split["test"]
log(f"train {len(train)}, val {len(val)}, test {len(test)}")

opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
EPOCHS = max(20, min(60, round(8000 / N)))
MIN_EP = 10  # no early stop before this (small-N collapse guard)
rng = random.Random(0)
BS = 16
log(f"training: N={N}, epoch cap {EPOCHS}")


def evaluate(names, tag, save=False):
    model.eval()
    dices, confs, rows = [], [], []
    with torch.no_grad():
        for x, y, chunk in batches(names, BS):
            lg = model(x)["out"]
            d = dice_per_image(lg, y)
            c = frame_conf(lg)
            dices += d
            confs += c
            rows += [{"frame": n, "dice": round(dd, 4),
                      "conf": round(cc, 4)}
                     for n, dd, cc in zip(chunk, d, c)]
    md = sum(dices) / len(dices)
    log(f"== {tag}: mean Dice {md:.4f}")
    if save:
        put_blob(f"frames_{tag}.json",
                 json.dumps(rows, indent=1).encode(), "application/json")
    return md, rows


best_val, bad = None, 0
for ep in range(EPOCHS):
    model.train()
    tot = 0.0
    nb = 0
    for x, y, _ in batches(train, BS, shuffle=True, rng=rng):
        lg = model(x)["out"]
        loss = F.cross_entropy(
            lg, y, weight=torch.tensor([0.2, 1.0, 1.0]).cuda())
        loss.backward()
        opt.step()
        opt.zero_grad()
        tot += loss.item()
        nb += 1
    vd, _ = evaluate(val, f"val_ep{ep+1}")
    log(f"epoch {ep+1}: loss {tot/max(nb,1):.4f}, val Dice {vd:.4f}")
    if best_val is None or vd > best_val + 1e-4:
        best_val, bad = vd, 0
        torch.save(model.state_dict(), "/tmp/best.pt")
    else:
        bad += 1
        if bad >= 4 and ep + 1 >= MIN_EP:
            log(f"early stop after epoch {ep+1} (best val {best_val:.4f})")
            break
model.load_state_dict(torch.load("/tmp/best.pt"))
log(f"restored best-val weights (val Dice {best_val:.4f})")

md, rows = evaluate(test, "test", save=True)

# risk-coverage: drop least-confident k%, Dice on the rest
rows_sorted = sorted(rows, key=lambda r: r["conf"])
rc = {}
for k in (0, 10, 20, 30):
    kept = rows_sorted[int(len(rows_sorted) * k / 100):]
    rc[str(k)] = round(sum(r["dice"] for r in kept) / len(kept), 4)
log(f"risk-coverage (drop k% least confident -> Dice): {rc}")

# ---------------- time-lapse waveform stage ----------------
log("downloading series...")
urllib.request.urlretrieve(os.environ["SERIES_URL"], "/tmp/series.zip")
os.makedirs("/tmp/series", exist_ok=True)
with zipfile.ZipFile("/tmp/series.zip") as z:
    z.extractall("/tmp/series")
sframes = sorted(f for f in os.listdir("/tmp/series") if f.endswith(".jpg"))
log(f"series frames: {len(sframes)}")

def prep_series(name):
    im = Image.open(os.path.join("/tmp/series", name)).convert("L")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2,
                  (w + s) // 2, (h + s) // 2)).resize((300, 300))
    a = np.array(im, dtype=np.float32) / 255.0
    return torch.from_numpy(a)[None].repeat(3, 1, 1)

model.eval()
series_rows = []
with torch.no_grad():
    for i in range(0, len(sframes), 32):
        chunk = sframes[i:i + 32]
        x = torch.stack([prep_series(n) for n in chunk]).cuda()
        lg = model(x)["out"]
        pred = lg.argmax(1)
        conf = frame_conf(lg)
        for j, n in enumerate(chunk):
            series_rows.append({
                "frame": n,
                "atrium_px": int((pred[j] == 1).sum().item()),
                "ventricle_px": int((pred[j] == 2).sum().item()),
                "conf": round(conf[j], 4)})
        if i % 160 == 0:
            log(f"  series {i}/{len(sframes)}")
put_blob("series_metrics.json",
         json.dumps(series_rows, indent=1).encode(), "application/json")

# overlays for 3 frames (visual proof)
from PIL import Image as PImage
for n in (sframes[50], sframes[250], sframes[450]):
    x = prep_series(n)[None].cuda()
    with torch.no_grad():
        pred = model(x)["out"].argmax(1)[0].cpu().numpy()
    base = (x[0, 0].cpu().numpy() * 255).astype("uint8")
    rgb = np.stack([base] * 3, -1)
    rgb[pred == 1] = (rgb[pred == 1] * 0.4 + np.array([255, 80, 80]) * 0.6).astype("uint8")
    rgb[pred == 2] = (rgb[pred == 2] * 0.4 + np.array([80, 120, 255]) * 0.6).astype("uint8")
    import io
    buf = io.BytesIO()
    PImage.fromarray(rgb).save(buf, format="PNG")
    put_blob(f"overlay_{n}.png", buf.getvalue(), "image/png")
log("overlays saved")

res = {"exp": "zebra-prizm-demo", "n_frames": N,
       "test_mean_dice": round(md, 4), "risk_coverage": rc,
       "series_frames": len(sframes),
       "minutes": round((time.time() - t0) / 60, 1)}
put_blob("result.json", json.dumps(res, indent=1).encode(),
         "application/json")
log(f"DONE {TAG}: Dice {md:.4f}")
