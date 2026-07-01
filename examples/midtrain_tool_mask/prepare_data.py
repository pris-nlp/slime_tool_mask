"""Prepare a mixed mid-training dataset for slime (general pretrain text + agent trajectories).

Produces ONE JSONL file with a unified schema that ``slime.rollout.sft_rollout`` consumes with
``--loss-mask-type qwen_agent``:

    {"messages": [...], "tools": [...]?, "metadata": {"mask_mode": "full"|"agent", ...}}

- General / pretrain rows (dolma):   mask_mode="full"  -> raw next-token loss on all tokens
      messages = [{"role": "text", "content": <document text>}]
      (the "text" role is NOT rendered through the chat template; sft_rollout tokenizes it raw)
- Agent rows (optional --agent-data): mask_mode="agent" -> SFT-style mask + controllable tool loss
      messages = [ ...chat turns incl. role:"tool"... ], tools = [ ...function schemas... ]

Why single-file / bounded: slime loads the ENTIRE prompt dataset into memory and shuffles it in
process (``--rollout-shuffle``), so you must subsample the 100B-token corpus to a token budget that
fits RAM. Rows are written general-first then agent; you do NOT need to shuffle here — slime shuffles
(and interleaves full/agent) every epoch with ``--rollout-shuffle`` / ``--rollout-seed``.

Example:
    pip install zstandard
    python examples/midtrain_tool_mask/prepare_data.py \
        --dolma-dir /mnt/project/llm/users/yanxu.chen/data/dolma3_dolmino_mix-100B-1025 \
        --output ./data/midtrain/mix.jsonl \
        --max-docs 2000000 \
        --agent-data ./data/midtrain/agent_trajectories.jsonl
"""

import argparse
import json
import os

import zstandard  # pip install zstandard


def iter_zst_jsonl(path):
    dctx = zstandard.ZstdDecompressor()
    with open(path, "rb") as fh:
        import io

        for line in io.TextIOWrapper(dctx.stream_reader(fh), encoding="utf-8"):
            line = line.strip()
            if line:
                yield json.loads(line)


def iter_plain(path):
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
    elif path.endswith(".parquet"):
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches():
            yield from batch.to_pylist()
    else:
        raise ValueError(f"Unsupported agent-data format: {path} (use .jsonl or .parquet)")


def collect_dolma_shards(dolma_dir):
    """Return {subdir_name: [shard_path, ...]} for data/<subdir>/*.jsonl.zst."""
    root = os.path.join(dolma_dir, "data")
    shards = {}
    for sub in sorted(os.listdir(root)):
        subdir = os.path.join(root, sub)
        if not os.path.isdir(subdir):
            continue
        parts = sorted(p for p in os.listdir(subdir) if p.endswith(".jsonl.zst"))
        if parts:
            shards[sub] = [os.path.join(subdir, p) for p in parts]
    return shards


def gen_dolma_rows(dolma_dir, max_docs, max_docs_per_subdir, max_doc_chars, text_key, id_key):
    """Yield unified 'full' rows, round-robin across subdirs for topic diversity."""
    shards = collect_dolma_shards(dolma_dir)
    if not shards:
        raise SystemExit(f"No .jsonl.zst shards found under {dolma_dir}/data/*/")

    iters = {sub: _subdir_iter(paths) for sub, paths in shards.items()}
    per_subdir_count = {sub: 0 for sub in shards}
    emitted = 0
    skipped_long = 0

    active = list(iters.keys())
    while active and (max_docs is None or emitted < max_docs):
        for sub in list(active):
            if max_docs is not None and emitted >= max_docs:
                break
            if max_docs_per_subdir is not None and per_subdir_count[sub] >= max_docs_per_subdir:
                active.remove(sub)
                continue
            try:
                obj = next(iters[sub])
            except StopIteration:
                active.remove(sub)
                continue
            text = obj.get(text_key)
            if not text:
                continue
            if max_doc_chars is not None and len(text) > max_doc_chars:
                skipped_long += 1
                continue
            per_subdir_count[sub] += 1
            emitted += 1
            yield {
                "messages": [{"role": "text", "content": text}],
                "metadata": {"mask_mode": "full", "source": sub, "id": obj.get(id_key)},
            }
    print(f"[dolma] emitted={emitted} skipped_long(>{max_doc_chars} chars)={skipped_long}")


def _subdir_iter(paths):
    for p in paths:
        yield from iter_zst_jsonl(p)


def gen_agent_rows(agent_data, repeat, messages_key, tools_key):
    total = 0
    for _ in range(repeat):
        for obj in iter_plain(agent_data):
            messages = obj.get(messages_key)
            if not messages:
                continue
            row = {"messages": messages, "metadata": {"mask_mode": "agent"}}
            tools = obj.get(tools_key)
            if tools is not None:
                row["tools"] = tools
            # carry through any existing metadata (without clobbering mask_mode)
            if isinstance(obj.get("metadata"), dict):
                for k, v in obj["metadata"].items():
                    row["metadata"].setdefault(k, v)
            total += 1
            yield row
    print(f"[agent] emitted={total} (repeat={repeat})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dolma-dir", required=True, help="Root of dolma3_dolmino_mix (contains data/<subdir>/*.jsonl.zst)")
    ap.add_argument("--output", required=True, help="Output .jsonl path")
    ap.add_argument("--max-docs", type=int, default=1_000_000, help="Total general docs to emit (RAM-bounded).")
    ap.add_argument("--max-docs-per-subdir", type=int, default=None, help="Optional cap per topic subdir.")
    ap.add_argument("--max-doc-chars", type=int, default=400_000, help="Skip pathologically long docs (~100k tokens).")
    ap.add_argument("--text-key", default="text")
    ap.add_argument("--id-key", default="id")
    ap.add_argument("--agent-data", default=None, help="Optional agent trajectories (.jsonl/.parquet).")
    ap.add_argument("--agent-messages-key", default="messages")
    ap.add_argument("--agent-tools-key", default="tools")
    ap.add_argument("--agent-repeat", type=int, default=1, help="Upsample agent data by this factor.")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    n_full = n_agent = 0
    with open(args.output, "w", encoding="utf-8") as out:
        for row in gen_dolma_rows(
            args.dolma_dir, args.max_docs, args.max_docs_per_subdir, args.max_doc_chars, args.text_key, args.id_key
        ):
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_full += 1
        if args.agent_data:
            for row in gen_agent_rows(args.agent_data, args.agent_repeat, args.agent_messages_key, args.agent_tools_key):
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_agent += 1

    total = n_full + n_agent
    approx_tokens = n_full * 1560  # ~mean dolma doc length observed for this corpus
    print(
        f"[done] wrote {total} rows -> {args.output} "
        f"(full={n_full}, agent={n_agent}, ~{approx_tokens/1e9:.2f}B general tokens). "
        f"Feed with --prompt-data {args.output} --input-key messages --tool-key tools "
        f"--metadata-key metadata --rollout-shuffle (slime shuffles & interleaves per epoch)."
    )


if __name__ == "__main__":
    main()
