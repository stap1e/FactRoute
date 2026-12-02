# FactRoute — agent guidelines

## Environment
Run inside the host conda env `rg` (torch 2.11.0+cu126, transformers 5.8.0,
peft 0.19.1). No separate env is created for this repo.

## Structure
`factroute/` is the package (data -> models -> losses -> training ->
evaluation -> analysis, one-directional). `scripts/` are thin entry points
that pin a GPU BEFORE importing torch (`_gpu_pin.py`). Never import scripts
from the package. Routing is gated to Phase 4 — do not implement a trainable
router without the H3 gate passing first.

## GPU discipline
* One run = one card: `CUDA_VISIBLE_DEVICES=<n>` (scripts accept `-g N`).
* NEVER kill GPU processes you don't own — pick a free card
  (`nvidia-smi --query-gpu=index,memory.used --format=csv,noheader`).
* The host runs OTHER projects' chains on fixed cards; check before you start.

## Invariants
* Machine-specific paths live ONLY in `configs/paths.yaml` (gitignored, never
  committed; the tracked template is `configs/paths.example.yaml`).
* Always tokenise with `add_special_tokens=False` (chat template emits
  `<bos>`; defaults double-add it). Generation eos stays `[1, 106]`.
* Label masks are prefix-verified — `build_labels` raises on drift instead
  of mis-masking.
* LoRA target regex must keep excluding the SigLIP vision tower (it also has
  q/k/v_proj). peft 0.19 kwargs: `lora_alpha` / `lora_dropout`.
* Predictions JSONL goes through `factroute.utils.jsonl` (schema-checked).
* Never commit clinical data, model weights, credentials, or host paths
  (`outputs/`, `data/` are gitignored).
* Source annotation files are READ-ONLY (never modify; cleaned variants are
  new files).
* Mark anything not run as NOT_RUN / BLOCKED / FAILED — never fabricate
  results, metrics, or figures.

## Style
Four-space indent, PEP 8, snake_case, one responsibility per module, module
docstring stating the contract. Match the surrounding tone; no formatter
churn. Commits: short imperative summaries naming the module touched.

## Stop conditions (spec §21)
Phase 0–2 only, until the user approves Phase 3. No full-dataset training,
no multi-model training, no untested trainable router.
