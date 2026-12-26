# How many labels?

**How many human-corrected examples does a model need before you can trust it — and can the model tell you when not to?**

I measured this with one protocol in two very different domains:

1. **Historical handwriting** (1700s Swedish court records, Svea hovrätt benchmark)
2. **Zebrafish heart imaging** (PRIZM larval cardiac dataset)

Same design in both: disjoint held-out test (by page / by fish), nested training subsets (N = 50…800 labeled units), train-to-convergence with early stopping, and per-item confidence.

## Result 1 — Architecture dominates annotation budget (handwriting)

![HTR curves](figures/curve_swedish_final.png)

- A generic 3B vision-language model (Qwen2.5-VL + QLoRA) starts at 114–140% CER (worse than useless: it over-generates) and **plateaus above 50% CER even with 800 corrected lines**.
- A domain specialist base (Riksarkivet's public Lion/TrOCR model) starts at 15–21% and crosses the **searchable threshold (15%) with ~100 corrected lines**; one scribe reaches **7.6% CER (readable) at 600 lines**.
- Practical rule that falls out: **2–4 corrected pages of a new scribe's hand are enough — if you start from the right base model.**

| Corrected lines | 0 | 100 | 200 | 400 | 600 | 800 |
|---|---|---|---|---|---|---|
| Scribe A (Lion base) | 20.6 | 15.1 | 13.1 | 11.9 | 10.2 | 9.6 |
| Scribe B (Lion base) | 14.7 | 10.5 | 9.5 | 8.2 | 7.6 | 8.2 |
| Scribe C, 1713 (Lion base) | 17.1 | 13.7 | 12.6 | 11.7 | — | — |
| Scribe B (generic VLM) | 114.1 | 61.9 | 60.9 | 55.9 | 53.5 | 50.4 |

*(CER %, micro-averaged on frozen page-disjoint test sets of 220–241 lines per scribe.)*

## Result 2 — The same threshold behaviour in microscopy (zebrafish)

![Zebrafish curve](figures/zebra_curve.png)

Chamber segmentation (DeepLabV3-R50, ImageNet backbone) on PRIZM's 300×300 heart frames, fish-disjoint test over 60 unseen fish:

| Annotated frames (fish) | 50 (5) | 100 (10) | 200 (20) | 400 (40) | 800 (80) |
|---|---|---|---|---|---|
| Mean chamber Dice | 0.23 | 0.77 | 0.79 | 0.83 | 0.86 |

Below ~100 frames the model collapses — and in that regime its confidence is *uninformative* (risk–coverage inverts). Calibration requires competence: confidence-based review routing only becomes reliable once the model clears the usability threshold.

**And competence is not calibration either:** on the adapted handwriting model (8.2% CER), per-line confidence clearly correlates with error (mean token log-prob −0.75 on the most accurate decile vs −1.44 on the least) — yet the least-confident 20% of lines capture only 17% of the character errors, and only 3 of 11 catastrophic lines. Naive sequence confidence is a signal, not a triage system. Principled uncertainty quantification remains the open problem.

## Result 3 — A usable functional readout from 800 labels

![Waveform](figures/zebra_waveform.png)

Running the 800-frame model across a full 590-frame time-lapse of an **unseen fish on raw microscope frames** recovers a clean cardiac rhythm: ventricle area oscillates with an autocorrelation period of 8 frames (~74 beats across the series), with per-frame confidence tracked throughout.

![Overlays](figures/overlays_strip.png)

## Why this matters

- **Archives:** most historical hands have no trained model. These curves say what it costs to change that: a few corrected pages, not a new corpus.
- **Biology / rare phenotypes:** rare means few labels by definition. The same curves + calibrated confidence say how much annotation a new assay needs, and when a model's output should be routed to an expert instead of trusted.

## Reproducing

`scripts/` contains the exact runners (Azure Container Apps serverless A100 jobs; all I/O via env-var SAS URLs, no secrets in code). `results/` has the per-run JSON summaries.

## Data & model credits

- Svea hovrätt 1713 benchmark: ArchiveTrust_HCR public release (D. Jönsson et al.), line crops + corrected ground truth.
- Swedish Lion base model: [Riksarkivet/trocr-base-handwritten-hist-swe-2](https://huggingface.co/Riksarkivet/trocr-base-handwritten-hist-swe-2) (Swedish National Archives).
- Zebrafish data: PRIZM supporting data, Kim et al., [figshare 32109697](https://doi.org/10.6084/m9.figshare.32109697).
- Base VLM: Qwen2.5-VL-3B-Instruct.

All experiments: one protocol, ~45 GPU-hours total on serverless A100.

## Author

Abhishek Jha — [GitHub](https://github.com/AbhiPandit1) · [Hugging Face](https://huggingface.co/abhishekjha1008)
