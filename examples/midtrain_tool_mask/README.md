# Mid-training with tool-response masking (Qwen2.5-7B)

Mixed mid-training: **general pretrain text** (full next-token loss) + **agent trajectories**
(SFT-style objective, with tool-response loss as the controlled ablation variable).

- Model: `/mnt/project/llm/users/yanxu.chen/model/Qwen2.5-7B`
- General data: `/mnt/project/llm/users/yanxu.chen/data/dolma3_dolmino_mix-100B-1025`
  (raw docs `{"text","id"}`, `.jsonl.zst`, 100 topic subdirs, ~140 GB) — trained with `mask_mode="full"`.

## What needs preparing (the two real gaps)

1. **Format** — slime's `read_file` only reads `.jsonl` / `.parquet`, **not** `.jsonl.zst`.
   `prepare_data.py` decompresses + converts.
2. **Raw-text semantics** — the SFT pipeline normally forces everything through the Qwen chat
   template. Pretrain docs must NOT be `<|im_start|>`-wrapped. Rows tagged `mask_mode="full"` are
   tokenized **raw** (no template, EOS document separator, all tokens loss=1) by
   `MultiTurnLossMaskGenerator.gen_pretrain_full_loss`. Represent each doc as
   `{"role": "text", "content": <doc>}` (the `"text"` role signals raw tokenization).

Also note: slime loads the **entire** prompt dataset into RAM and shuffles it in-process, so you must
**subsample** the 100B-token corpus to a token budget that fits memory (`--max-docs`).

## Steps

```bash
pip install zstandard

# 1) Build the mixed dataset (general-first, agent appended; slime interleaves via shuffle).
python examples/midtrain_tool_mask/prepare_data.py \
  --dolma-dir /mnt/project/llm/users/yanxu.chen/data/dolma3_dolmino_mix-100B-1025 \
  --output ./data/midtrain/mix.jsonl \
  --max-docs 2000000 \
  --agent-data ./data/midtrain/agent_trajectories.jsonl     # optional; omit for general-only

# 2) Convert HF -> torch_dist once (uncomment the CONVERT block in the .sh, or run directly):
source scripts/models/qwen2.5-7B.sh
PYTHONPATH=<Megatron-LM> python tools/convert_hf_to_torch_dist.py \
  ${MODEL_ARGS[@]} \
  --hf-checkpoint /mnt/project/llm/users/yanxu.chen/model/Qwen2.5-7B \
  --save /mnt/project/llm/users/yanxu.chen/model/Qwen2.5-7B_torch_dist

# 3) Run one ablation arm (repeat for each ratio).
for R in 1.0 0.0 0.3 0.5 0.7; do
  TOOL_RESPONSE_MASK_RATIO=$R bash examples/midtrain_tool_mask/midtrain_qwen2.5_7b.sh
done
```

## Data schema produced

```jsonc
// general pretrain doc (full loss, raw tokenized, no chat template)
{"messages": [{"role": "text", "content": "<document>"}],
 "metadata": {"mask_mode": "full", "source": "<subdir>", "id": "..."}}

// agent trajectory (SFT-style mask; tool-response content controlled by ratio)
{"messages": [ {"role":"user",...}, {"role":"assistant","tool_calls":[...]}, {"role":"tool","content":"..."}, ... ],
 "tools": [ {"type":"function","function":{...}} ],
 "metadata": {"mask_mode": "agent"}}
```

## FAQ

- **Does slime shuffle automatically?** Yes — `--rollout-shuffle` shuffles the whole dataset every
  epoch with `--rollout-seed` (default 42), which also interleaves the `full` and `agent` rows. You do
  not need to pre-shuffle; you only need to subsample to fit RAM.
- **Which `mask_mode` default?** The script uses `--default-mask-mode full` (pretrain-heavy mix), so a
  row missing the field is treated as pretraining text, never accidentally over-masked. Best practice:
  label every row explicitly. `sft_rollout` logs the realized `mask_mode` distribution + tool-content
  loss ratio each batch — watch it on the first steps to confirm the mix is what you expect.
- **Only the ratio changes across arms.** Everything else (data, seed, mask semantics) is fixed;
  `ratio=1.0` is byte-identical to the standard Qwen SFT mask. No Megatron changes are involved.
```
