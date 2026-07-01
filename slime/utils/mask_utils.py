import hashlib
import random

from transformers import AutoTokenizer


def get_response_lengths(loss_masks: list[list[int]]) -> list[int]:
    # return the lengths starting from the first occurrence of 1 to the end of each loss mask
    return [len(mask[mask.index(1) :]) if 1 in mask else 0 for mask in loss_masks]


def stable_seed(base_seed: int, token_ids: list[int]) -> int:
    """Deterministic seed derived from ``base_seed`` and ``token_ids``.

    Uses ``hashlib.sha256`` (NOT Python's builtin ``hash()``, which is salted by
    ``PYTHONHASHSEED`` and therefore not reproducible across processes/versions) so partial
    tool-response masking is identical across runs, ranks, and resumes.
    """
    h = hashlib.sha256()
    h.update(str(base_seed).encode("utf-8"))
    h.update(b"|")
    h.update(",".join(map(str, token_ids)).encode("utf-8"))
    return int.from_bytes(h.digest()[:8], "big", signed=False)


class MultiTurnLossMaskGenerator:
    def __init__(
        self,
        tokenizer: AutoTokenizer,
        tokenizer_type: str = "qwen",
        tool_response_mask_ratio: float = 1.0,
        tool_response_mask_seed: int = 42,
        pretrain_append_eos: bool = True,
    ):
        self.tokenizer = tokenizer
        self.tokenizer_type = tokenizer_type
        # For mask_mode="full" (ordinary pretraining-style samples): append an EOS document
        # separator after the raw-tokenized text so the model learns document boundaries.
        self.pretrain_append_eos = pretrain_append_eos
        # Fraction of tool-response *content* tokens to MASK (loss=0). 1.0 == standard SFT-style
        # agent mask (current "qwen" behavior); 0.0 == all observation tokens trained; in-between
        # == partial. Only used by the "qwen_agent" mask type. See gen_multi_turn_loss_mask_qwen_agent.
        self.tool_response_mask_ratio = tool_response_mask_ratio
        self.tool_response_mask_seed = tool_response_mask_seed
        self.system_message_length = 0
        self.gen_token_length = 0
        if self.tokenizer_type in ("qwen", "qwen3", "qwen_agent"):
            self.system_message_length, self.gen_token_length = self.get_system_message_length()

    def get_response_lengths(self, loss_masks: list[list[int]]) -> list[int]:
        return get_response_lengths(loss_masks)

    def find_all_sublist_indices(self, main_list, sublist):
        sublist_len = len(sublist)
        indices = []
        for i in range(len(main_list) - sublist_len + 1):
            if main_list[i : i + sublist_len] == sublist:
                indices.append(i)
        return indices

    def get_system_message_length(self) -> tuple[int, int]:
        test_string = "FOR TESTING ONLY"
        test_messages = [
            {"role": "user", "content": test_string},
            {"role": "user", "content": test_string},
        ]
        raw_token_ids = self.tokenizer(test_string, add_special_tokens=False)["input_ids"]
        chat_template_token = self.tokenizer.apply_chat_template(
            test_messages, add_special_tokens=False, tokenize=False
        )
        chat_template_token_ids = self.tokenizer(chat_template_token, add_special_tokens=False)["input_ids"]
        idx_1, idx_2 = self.find_all_sublist_indices(chat_template_token_ids, raw_token_ids)
        end_interval = len(chat_template_token_ids) - len(raw_token_ids) - idx_2
        gen_token_length = len(
            self.tokenizer.apply_chat_template(
                test_messages,
                add_special_tokens=False,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
            )
        ) - len(chat_template_token_ids)

        system_message_length = idx_1 - ((idx_2 - idx_1) - end_interval - len(raw_token_ids))
        return system_message_length, gen_token_length

    def gen_multi_turn_loss_mask_qwen(
        self, messages: list[dict], tools: list[dict] = None
    ) -> tuple[list[int], list[int]]:
        token_ids, loss_mask, _ = self.gen_qwen_base_mask_and_tool_indices(messages, tools)
        return token_ids, loss_mask

    def gen_qwen_base_mask_and_tool_indices(
        self, messages: list[dict], tools: list[dict] = None
    ) -> tuple[list[int], list[int], list[int]]:
        """Single implementation of the Qwen2.5 per-message mask loop.

        Returns ``(token_ids, loss_mask, tool_content_indices)`` where ``loss_mask`` is the standard
        SFT-style agent mask (assistant content/tool-call unmasked, everything else masked) and
        ``tool_content_indices`` are the **global** token positions of the *content* inside each
        ``<tool_response>...</tool_response>`` block. The base mask is produced exactly as before, so
        ``gen_multi_turn_loss_mask_qwen`` (which returns the first two values) stays byte-identical.

        Tool-content indices are collected from the *same isolated per-message render* that produces
        ``token_ids`` (see the chat-template context-dependence note in the plan): each message is
        rendered alone, so every tool message gets a full standalone wrapper and consecutive tool
        messages each get their own — and the localization therefore aligns with ``token_ids`` by
        construction. A per-message assertion proves byte-identical tokenization.
        """
        all_loss_masks: list[int] = []
        all_token_ids: list[int] = []
        tool_content_indices: list[int] = []

        for i, message in enumerate(messages):
            if i == 0:
                full_ids = self.tokenizer.apply_chat_template(
                    [message], tokenize=True, tools=tools, return_dict=False
                )
            else:
                full_ids = self.tokenizer.apply_chat_template([message], tokenize=True, return_dict=False)

            prefix_len = self.system_message_length if (message["role"] != "system" and i > 0) else 0
            message_ids = full_ids[prefix_len:]

            if message["role"] == "assistant":
                loss_mask = [0] * self.gen_token_length + [1] * (len(message_ids) - self.gen_token_length)
            else:
                loss_mask = [0] * len(message_ids)

            if message.get("step_loss_mask", 1) != 1:
                loss_mask = [0] * len(message_ids)

            # Record tool-response *content* token positions from this same isolated render.
            if message["role"] == "tool":
                base_global = len(all_token_ids)
                tool_content_indices.extend(
                    base_global + local_idx
                    for local_idx in self._locate_tool_content_token_indices(
                        message, full_ids, prefix_len, with_tools=(i == 0), tools=tools
                    )
                )

            all_loss_masks.extend(loss_mask)
            all_token_ids.extend(message_ids)

        return all_token_ids, all_loss_masks, tool_content_indices

    def _locate_tool_content_token_indices(
        self,
        message: dict,
        full_ids: list[int],
        prefix_len: int,
        *,
        with_tools: bool,
        tools: list[dict] = None,
    ) -> list[int]:
        """Return token indices (in the *stripped* message frame) of the tool-response content.

        Renders the same single ``message`` to text, tokenizes with offsets, asserts the ids match
        ``full_ids`` (the ids the base loop computed for this message), then bounds the content span
        by the *known* ``content`` length (NOT by searching for the closing ``</tool_response>``, which
        could be fooled by marker-like text inside the tool output). Only tokens whose char offset is
        fully contained in the content span are returned.
        """
        if with_tools:
            text = self.tokenizer.apply_chat_template([message], tokenize=False, tools=tools, return_dict=False)
        else:
            text = self.tokenizer.apply_chat_template([message], tokenize=False, return_dict=False)

        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.get("offset_mapping")
        if offsets is None:
            raise ValueError(
                "qwen_agent tool-response localization requires a fast tokenizer with "
                "`return_offsets_mapping` support."
            )
        assert enc["input_ids"] == full_ids, (
            "Tool-message offset render does not match the base loop tokenization "
            f"({len(enc['input_ids'])=} vs {len(full_ids)=}); offset alignment cannot be trusted."
        )

        content = message["content"]
        if not isinstance(content, str):
            raise ValueError(f"qwen_agent expects string tool content, got {type(content)}.")

        marker = "<tool_response>"
        marker_pos = text.index(marker)  # first occurrence is the template opener (precedes content)
        start = marker_pos + len(marker)
        if text[start : start + 1] == "\n":
            start += 1
        end = start + len(content)
        assert text[start:end] == content, (
            "Failed to bound <tool_response> content by known length; the chat template may have "
            "altered the raw content."
        )

        indices = []
        for local_idx, (tok_start, tok_end) in enumerate(offsets):
            if tok_end <= tok_start:  # empty/special token span
                continue
            if tok_start >= start and tok_end <= end:  # fully contained — no overlap inclusion
                stripped_idx = local_idx - prefix_len
                if stripped_idx >= 0:
                    indices.append(stripped_idx)
        return indices

    def gen_pretrain_full_loss(self, messages: list[dict]) -> tuple[list[int], list[int]]:
        """Raw continual-pretraining tokens for an ordinary (non-agent) mid-training sample.

        The document text is the concatenation of the string ``content`` of ``messages`` (typically a
        single ``{"role": "text", "content": <doc>}``). It is tokenized directly with
        ``add_special_tokens=False`` — NO chat template — and an EOS separator is optionally appended.
        The loss mask is all ones (every token trained).
        """
        text = "".join(m["content"] for m in messages if isinstance(m.get("content"), str))
        token_ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        if self.pretrain_append_eos and self.tokenizer.eos_token_id is not None:
            token_ids = token_ids + [self.tokenizer.eos_token_id]
        return token_ids, [1] * len(token_ids)

    def gen_multi_turn_loss_mask_qwen_agent(
        self, messages: list[dict], tools: list[dict] = None, mask_mode: str = "agent"
    ) -> tuple[list[int], list[int]]:
        """Qwen2.5 mask with controllable tool-response masking.

        ``mask_mode="full"`` → ordinary pretraining-style sample (all tokens trained). NOT a no-mask
        agent trajectory. ``mask_mode="agent"`` → standard SFT-style agent mask, then overwrite only
        the tool-response content per ``tool_response_mask_ratio`` (r):
          r==1.0 → all observation masked (== base "qwen");  r==0.0 → all observation trained;
          0<r<1 → deterministically mask exactly ``round(r*N)`` of the N observation tokens
                   (sample-aggregate fraction, seeded so it is reproducible/resume-safe).

        ``mask_mode="full"`` tokenizes the raw concatenated message content **directly** (NO chat
        template / no ``<|im_start|>`` wrapping) with an optional EOS separator and an all-ones mask —
        the standard continual-pretraining objective for ordinary mid-training corpora.
        """
        if mask_mode == "full":
            return self.gen_pretrain_full_loss(messages)

        token_ids, base_loss_mask, tool_idx = self.gen_qwen_base_mask_and_tool_indices(messages, tools)

        loss_mask = list(base_loss_mask)
        r = self.tool_response_mask_ratio
        if r <= 0.0:
            for idx in tool_idx:
                loss_mask[idx] = 1
        elif r >= 1.0:
            for idx in tool_idx:
                loss_mask[idx] = 0
        else:
            k = round(r * len(tool_idx))
            rng = random.Random(stable_seed(self.tool_response_mask_seed, token_ids))
            masked = set(rng.sample(tool_idx, k)) if tool_idx else set()
            for idx in tool_idx:
                loss_mask[idx] = 0 if idx in masked else 1

        return token_ids, loss_mask

    def gen_multi_turn_loss_mask_qwen3(
        self, messages: list[dict], tools: list[dict] = None
    ) -> tuple[list[int], list[int]]:
        all_loss_masks = []
        all_token_ids = []

        prefix_message = {"role": "user", "content": "FOR CALCULATING LOSS MASK ONLY"}
        prefix_token_ids = self.tokenizer.apply_chat_template([prefix_message], tokenize=True, return_dict=False)

        for i, message in enumerate(messages):
            if i == 0:
                tailed_message_ids = self.tokenizer.apply_chat_template(
                    [message, prefix_message],
                    tokenize=True,
                    tools=tools,
                    return_dict=False,
                )
                message_ids = tailed_message_ids[: -len(prefix_token_ids)]
            else:
                prefixed_message_ids = self.tokenizer.apply_chat_template(
                    [prefix_message, message],
                    tokenize=True,
                    return_dict=False,
                )
                message_ids = prefixed_message_ids[len(prefix_token_ids) :]

            if message["role"] != "system" and i > 0:
                message_ids = message_ids[self.system_message_length :]

            if message["role"] == "assistant":
                loss_mask = [0] * self.gen_token_length + [1] * (len(message_ids) - self.gen_token_length)
            else:
                loss_mask = [0] * len(message_ids)

            if message.get("step_loss_mask", 1) != 1:
                loss_mask = [0] * len(message_ids)

            all_loss_masks.extend(loss_mask)
            all_token_ids.extend(message_ids)

        return all_token_ids, all_loss_masks

    def gen_multi_turn_loss_mask_qwen3_5(
        self, messages: list[dict], tools: list[dict] = None
    ) -> tuple[list[int], list[int]]:
        rendered_text = self.tokenizer.apply_chat_template(messages, tokenize=False, tools=tools, return_dict=False)
        tokenized = self.tokenizer(rendered_text, add_special_tokens=False, return_offsets_mapping=True)
        token_ids = tokenized["input_ids"]
        offset_mapping = tokenized.get("offset_mapping")

        if offset_mapping is None:
            raise ValueError(
                "Qwen3.5 loss mask generation requires a fast tokenizer " "with `return_offsets_mapping` support."
            )

        expected_token_ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, tools=tools, return_dict=False
        )
        if token_ids != expected_token_ids:
            raise ValueError(
                "Qwen3.5 rendered text tokenization does not match "
                "`apply_chat_template(..., tokenize=True)` output."
            )

        assistant_header = "<|im_start|>assistant\n"
        think_prefix = "<think>\n"
        end_marker = "<|im_end|>"

        char_mask = [0] * len(rendered_text)
        cursor = 0

        for message in messages:
            if message["role"] != "assistant":
                continue

            header_pos = rendered_text.find(assistant_header, cursor)
            if header_pos < 0:
                raise ValueError("Failed to locate assistant message in rendered Qwen3.5 chat template output.")

            content_start = header_pos + len(assistant_header)
            end_pos = rendered_text.find(end_marker, content_start)
            if end_pos < 0:
                raise ValueError("Failed to locate <|im_end|> for assistant message in rendered text.")

            span_end = end_pos + len(end_marker)
            if span_end < len(rendered_text) and rendered_text[span_end] == "\n":
                span_end += 1
            cursor = span_end

            if message.get("step_loss_mask", 1) != 1:
                continue

            if rendered_text[content_start : content_start + len(think_prefix)] == think_prefix:
                mask_start = content_start + len(think_prefix)
            else:
                mask_start = content_start

            for pos in range(mask_start, span_end):
                char_mask[pos] = 1

        char_mask_prefix_sum = [0]
        for value in char_mask:
            char_mask_prefix_sum.append(char_mask_prefix_sum[-1] + value)

        loss_mask = []
        for start, end in offset_mapping:
            if end <= start:
                loss_mask.append(0)
            else:
                loss_mask.append(1 if char_mask_prefix_sum[end] - char_mask_prefix_sum[start] > 0 else 0)

        return token_ids, loss_mask

    def gen_multi_turn_loss_mask_gemma4(
        self, messages: list[dict], tools: list[dict] = None
    ) -> tuple[list[int], list[int]]:
        """Mask assistant content plus ``<turn|>`` in Gemma4 chat templates."""
        rendered_text = self.tokenizer.apply_chat_template(messages, tokenize=False, tools=tools, return_dict=False)
        tokenized = self.tokenizer(rendered_text, add_special_tokens=False, return_offsets_mapping=True)
        token_ids = tokenized["input_ids"]
        offset_mapping = tokenized.get("offset_mapping")

        if offset_mapping is None:
            raise ValueError(
                "Gemma4 loss mask generation requires a fast tokenizer with `return_offsets_mapping` support."
            )

        expected_token_ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, tools=tools, return_dict=False
        )
        if token_ids != expected_token_ids:
            raise ValueError(
                "Gemma4 rendered text tokenization does not match " "`apply_chat_template(..., tokenize=True)` output."
            )

        assistant_header = "<|turn>model\n"
        think_open = "<|channel>thought\n"
        think_close = "<channel|>"
        end_marker = "<turn|>"

        char_mask = [0] * len(rendered_text)
        cursor = 0

        for message in messages:
            if message["role"] != "assistant":
                continue

            header_pos = rendered_text.find(assistant_header, cursor)
            if header_pos < 0:
                raise ValueError("Failed to locate assistant (model) turn in rendered Gemma4 chat template output.")

            content_start = header_pos + len(assistant_header)
            end_pos = rendered_text.find(end_marker, content_start)
            if end_pos < 0:
                raise ValueError("Failed to locate <turn|> for assistant message in rendered Gemma4 text.")

            span_end = end_pos + len(end_marker)
            if span_end < len(rendered_text) and rendered_text[span_end] == "\n":
                span_end += 1
            cursor = span_end

            if message.get("step_loss_mask", 1) != 1:
                continue

            mask_start = content_start
            if rendered_text[content_start : content_start + len(think_open)] == think_open:
                close_pos = rendered_text.find(think_close, content_start)
                if close_pos < 0:
                    raise ValueError("Found <|channel>thought open without matching <channel|> close.")
                mask_start = close_pos + len(think_close)

            for pos in range(mask_start, span_end):
                char_mask[pos] = 1

        char_mask_prefix_sum = [0]
        for value in char_mask:
            char_mask_prefix_sum.append(char_mask_prefix_sum[-1] + value)

        loss_mask = []
        for start, end in offset_mapping:
            if end <= start:
                loss_mask.append(0)
            else:
                loss_mask.append(1 if char_mask_prefix_sum[end] - char_mask_prefix_sum[start] > 0 else 0)

        return token_ids, loss_mask

    def gen_multi_turn_loss_mask_distill_qwen(
        self, messages: list[dict], tools: list[dict] = None
    ) -> tuple[list[int], list[int]]:
        prompt = self.tokenizer.apply_chat_template(
            messages[:1], tokenize=False, add_generation_prompt=True, tools=tools
        )
        response = messages[-1]["content"]
        prompt_tokens = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        response_tokens = self.tokenizer(response, add_special_tokens=False)["input_ids"]

        response_length = len(response_tokens)
        token_ids = prompt_tokens + response_tokens
        loss_mask = [0] * len(prompt_tokens) + [1] * response_length

        if messages[-1].get("step_loss_mask", 1) != 1:
            loss_mask = [0] * len(token_ids)
        return token_ids, loss_mask

    def get_loss_mask(
        self, messages: list[dict], tools: list[dict] = None, mask_mode: str = "agent"
    ) -> tuple[list[int], list[int]]:
        if self.tokenizer_type == "qwen_agent":
            return self.gen_multi_turn_loss_mask_qwen_agent(messages, tools, mask_mode=mask_mode)
        if self.tokenizer_type == "qwen":
            if "<｜Assistant｜>" in self.tokenizer.get_added_vocab():
                return self.gen_multi_turn_loss_mask_distill_qwen(messages, tools)

            return self.gen_multi_turn_loss_mask_qwen(messages, tools)
        elif self.tokenizer_type == "qwen3":
            return self.gen_multi_turn_loss_mask_qwen3(messages, tools)
        elif self.tokenizer_type == "qwen3_5":
            return self.gen_multi_turn_loss_mask_qwen3_5(messages, tools)
        elif self.tokenizer_type == "gemma4":
            return self.gen_multi_turn_loss_mask_gemma4(messages, tools)
        elif self.tokenizer_type == "distill_qwen":
            return self.gen_multi_turn_loss_mask_distill_qwen(messages, tools)
        else:
            raise ValueError(f"Unsupported tokenizer type: {self.tokenizer_type}")

    def get_loss_mask_with_multimodal_alignment(
        self, messages: list[dict], input_ids: list[int], tools: list[dict] = None
    ) -> tuple[list[int], list[int]]:
        text = []
        for msg in messages:
            if isinstance(msg.get("content"), list):
                text_parts = []
                for item in msg["content"]:
                    if isinstance(item, dict) and item.get("type") == "text":
                        text_parts.append(item.get("text", ""))
                    elif isinstance(item, str):
                        text_parts.append(item)
                text.append({"role": msg["role"], "content": " ".join(text_parts)})
            else:
                text.append(msg)

        _, loss_mask_text = self.get_loss_mask(text, tools=tools)

        diff = len(input_ids) - len(loss_mask_text)
        assert diff >= 0, (
            f"input_ids (length={len(input_ids)}) is shorter than text loss_mask (length={len(loss_mask_text)}) "
            f"Please check if processor and tokenizer tokenization are consistent."
        )
        loss_mask = [0] * diff + loss_mask_text

        return input_ids, loss_mask

    def get_text_from_loss_mask(self, token_ids: list[int], loss_masks: list[int]) -> list[str]:
        selected_texts = []
        current_tokens = []

        for idx, mask in enumerate(loss_masks):
            if mask == 1:
                current_tokens.append(token_ids[idx])
            elif current_tokens:
                selected_texts.append(self.tokenizer.decode(current_tokens))
                current_tokens = []

        if current_tokens:
            selected_texts.append(self.tokenizer.decode(current_tokens))

        return selected_texts
