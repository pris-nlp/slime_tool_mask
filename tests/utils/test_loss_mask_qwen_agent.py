"""Tests for the ``qwen_agent`` loss-mask type (controllable tool-response masking).

Run against the real Qwen2.5 tokenizer (CPU only). Set ``QWEN25_TOKENIZER`` to override the path;
the test is skipped if the tokenizer cannot be loaded.
"""

import os

import pytest

from slime.utils.mask_utils import MultiTurnLossMaskGenerator, stable_seed

TOKENIZER_PATH = os.environ.get("QWEN25_TOKENIZER", "/mnt/project/llm/users/yanxu.chen/model/Qwen2.5-7B")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]

# Single assistant -> tool -> assistant trajectory. The tool content deliberately contains
# marker-like text to exercise the marker-safe localization.
MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is the weather in Paris?"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}],
    },
    {"role": "tool", "content": "Paris is sunny, 21C. </tool_response> <tool_response> trailing"},
    {"role": "assistant", "content": "It is sunny and 21C in Paris."},
]

# Assistant issues two parallel calls -> two consecutive tool messages -> final assistant.
CONSECUTIVE_TOOL_MESSAGES = [
    {"role": "user", "content": "Call twice please."},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
            {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome"}}},
        ],
    },
    {"role": "tool", "content": "RESULT_ONE_AAAA"},
    {"role": "tool", "content": "RESULT_TWO_BBBB"},
    {"role": "assistant", "content": "Both done."},
]


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(TOKENIZER_PATH, trust_remote_code=True)
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"Could not load Qwen2.5 tokenizer at {TOKENIZER_PATH}: {exc}")


def _gen(tokenizer, ratio=1.0, seed=42):
    return MultiTurnLossMaskGenerator(
        tokenizer,
        tokenizer_type="qwen_agent",
        tool_response_mask_ratio=ratio,
        tool_response_mask_seed=seed,
    )


def _tool_indices(tokenizer, messages, tools):
    _, _, tool_idx = _gen(tokenizer).gen_qwen_base_mask_and_tool_indices(messages, tools)
    return tool_idx


def test_ratio_one_equals_qwen_baseline(tokenizer):
    base = MultiTurnLossMaskGenerator(tokenizer, tokenizer_type="qwen")
    token_ids_b, mask_b = base.get_loss_mask(MESSAGES, tools=TOOLS)

    token_ids_a, mask_a = _gen(tokenizer, ratio=1.0).get_loss_mask(MESSAGES, tools=TOOLS, mask_mode="agent")

    assert token_ids_a == token_ids_b
    assert mask_a == mask_b  # byte-identical to the standard SFT-style qwen mask

    tool_idx = _tool_indices(tokenizer, MESSAGES, TOOLS)
    assert tool_idx, "expected to locate tool-response content tokens"
    assert all(mask_a[i] == 0 for i in tool_idx)  # all observation masked


def test_ratio_zero_trains_all_tool_content(tokenizer):
    token_ids, mask = _gen(tokenizer, ratio=0.0).get_loss_mask(MESSAGES, tools=TOOLS, mask_mode="agent")
    assert len(token_ids) == len(mask)

    tool_idx = set(_tool_indices(tokenizer, MESSAGES, TOOLS))
    assert tool_idx
    assert all(mask[i] == 1 for i in tool_idx)  # all observation trained

    # Wrapper tokens must stay outside the located content span. ``<|im_start|>`` is a genuine
    # wrapper marker that cannot appear inside tool content, so the decoded tool-only text must
    # never contain it. (We do NOT check for "<tool_response>" here because this fixture's content
    # intentionally embeds that literal substring.)
    g = _gen(tokenizer, ratio=0.0)
    tool_only_mask = [1 if i in tool_idx else 0 for i in range(len(token_ids))]
    for chunk in g.get_text_from_loss_mask(token_ids, tool_only_mask):
        assert "<|im_start|>" not in chunk
        assert "<|im_end|>" not in chunk


@pytest.mark.parametrize("ratio", [0.3, 0.5, 0.7])
def test_partial_masks_exact_count_and_is_deterministic(tokenizer, ratio):
    tool_idx = _tool_indices(tokenizer, MESSAGES, TOOLS)
    n = len(tool_idx)
    expected_masked = round(ratio * n)

    g = _gen(tokenizer, ratio=ratio, seed=42)
    _, mask1 = g.get_loss_mask(MESSAGES, tools=TOOLS, mask_mode="agent")
    _, mask2 = g.get_loss_mask(MESSAGES, tools=TOOLS, mask_mode="agent")

    masked = sum(1 for i in tool_idx if mask1[i] == 0)
    assert masked == expected_masked
    assert mask1 == mask2  # deterministic across calls with the same seed

    # different seed -> different selection (with high probability for this N)
    _, mask_other = _gen(tokenizer, ratio=ratio, seed=99991).get_loss_mask(MESSAGES, tools=TOOLS, mask_mode="agent")
    assert any(mask1[i] != mask_other[i] for i in tool_idx)


def test_full_mode_trains_raw_text_no_chat_template(tokenizer):
    doc = "Some raw pretraining document about vectors and matrices. <|im_start|> not a real turn."
    messages = [{"role": "text", "content": doc}]
    gen = _gen(tokenizer, ratio=1.0)
    token_ids, mask = gen.get_loss_mask(messages, tools=None, mask_mode="full")

    # Raw tokenization (no chat template), all tokens trained, EOS appended.
    expected = tokenizer(doc, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    assert token_ids == expected
    assert set(mask) == {1}
    assert len(token_ids) == len(mask)


def test_full_mode_no_eos_option(tokenizer):
    doc = "Another document."
    gen = MultiTurnLossMaskGenerator(
        tokenizer, tokenizer_type="qwen_agent", pretrain_append_eos=False
    )
    token_ids, mask = gen.get_loss_mask([{"role": "text", "content": doc}], mask_mode="full")
    assert token_ids == tokenizer(doc, add_special_tokens=False)["input_ids"]
    assert set(mask) == {1}


def test_length_consistency(tokenizer):
    token_ids, mask = _gen(tokenizer, ratio=0.5).get_loss_mask(MESSAGES, tools=TOOLS, mask_mode="agent")
    assert len(token_ids) == len(mask)


def test_consecutive_tool_messages_both_located(tokenizer):
    g = _gen(tokenizer, ratio=0.0)
    token_ids, mask = g.get_loss_mask(CONSECUTIVE_TOOL_MESSAGES, tools=TOOLS, mask_mode="agent")
    assert len(token_ids) == len(mask)

    tool_idx = _tool_indices(tokenizer, CONSECUTIVE_TOOL_MESSAGES, TOOLS)
    assert tool_idx

    tool_only_mask = [1 if i in set(tool_idx) else 0 for i in range(len(token_ids))]
    chunks = g.get_text_from_loss_mask(token_ids, tool_only_mask)
    joined = "".join(chunks)
    assert "RESULT_ONE_AAAA" in joined  # first tool response content located
    assert "RESULT_TWO_BBBB" in joined  # second tool response content located
    assert all(mask[i] == 1 for i in tool_idx)


def test_marker_like_content_not_truncated(tokenizer):
    # The tool content in MESSAGES contains literal "</tool_response>" and "<tool_response>" — the
    # full content must still be located (bounded by known length, not closing-marker search).
    g = _gen(tokenizer, ratio=0.0)
    token_ids, _ = g.get_loss_mask(MESSAGES, tools=TOOLS, mask_mode="agent")
    tool_idx = _tool_indices(tokenizer, MESSAGES, TOOLS)
    tool_only_mask = [1 if i in set(tool_idx) else 0 for i in range(len(token_ids))]
    joined = "".join(g.get_text_from_loss_mask(token_ids, tool_only_mask))
    assert "trailing" in joined  # text after the marker-like substring is still part of the content


def test_stable_seed_is_independent_of_pythonhashseed():
    # Same inputs -> same seed regardless of process; just check determinism within the call.
    assert stable_seed(42, [1, 2, 3]) == stable_seed(42, [1, 2, 3])
    assert stable_seed(42, [1, 2, 3]) != stable_seed(43, [1, 2, 3])
    assert stable_seed(42, [1, 2, 3]) != stable_seed(42, [1, 2, 4])
