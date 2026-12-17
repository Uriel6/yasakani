# SPDX-License-Identifier: Apache-2.0
"""CPU-only coverage for Qwen4 historical tool-call rendering."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yasakani.qwen4_tokenizer import Qwen4ChatEncoder, Qwen4OutputStream, parse_assistant_response_ids


class _ByteTokenizer:
    special_tokens = {"<think>": 256, "</think>": 257, "<tool_call>": 258,
                      "</tool_call>": 259, "<|im_end|>": 260}

    def tokenize_segment(self, text, allow_special=False):
        if allow_special and text in self.special_tokens:
            return [self.special_tokens[text]]
        return list(text.encode("utf-8"))

    def decode_single_token_bytes(self, token_id):
        return bytes([token_id])

    def decode(self, ids):
        return bytes(ids).decode("utf-8")


class Qwen4Issue95Tests(unittest.TestCase):
    def test_history_has_no_inserted_separator(self):
        encoder = Qwen4ChatEncoder(None)
        call = {"type": "function", "function": {"name": "read", "arguments": '{"path": "main.py"}'}}
        suffix = "<tool_call>\n<function=read>\n<parameter=path>\nmain.py\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        for content, reasoning in (("por herr_00.", None), ("", None), ("", "Plan.")):
            with self.subTest(content=content, reasoning=reasoning):
                message = {"role": "assistant", "content": content, "reasoning_content": reasoning, "tool_calls": [call]}
                segments = encoder.encode([message], add_generation_prompt=False, preserve_thinking=True)
                rendered = "".join(s.text for s in segments)
                assistant = rendered[rendered.index("<|im_start|>assistant\n"):]
                self.assertEqual(assistant, "<|im_start|>assistant\n<think>" + (reasoning or "") + "</think>" + content + suffix)

    def test_history_boundary_for_split_text_and_final_media(self):
        encoder = Qwen4ChatEncoder(None)
        call = {"name": "read", "arguments": {"path": "main.py"}}
        vision = "<|vision_start|><|image_pad|><|vision_end|>"
        for content, expected in (
            (["Text.", "\n\n"], "Text."),
            (["Text.", {"type": "image"}], "Text." + vision),
            (" \t\n", ""),
        ):
            with self.subTest(content=content):
                result = encoder.render_string([
                    {"role": "assistant", "content": content, "tool_calls": [call, call]},
                ])
                self.assertIn("</think>" + expected + "<tool_call>\n", result)
                self.assertIn("</tool_call><tool_call>\n", result)

    def test_generated_tool_call_parsers_accept_newline_variants(self):
        tok = _ByteTokenizer()
        tools = [{"type": "function", "function": {"name": "read", "parameters": {
            "type": "object", "properties": {"path": {"type": "string"}}}}}]
        expected_call = {"name": "read", "arguments": {"path": "main.py"}}
        body = "\n<function=read>\n<parameter=path>\nmain.py\n</parameter>\n</function>\n"
        for content in ("Text\n", "Text\n\n", ""):
            with self.subTest(content=content):
                ids = ([tok.special_tokens["<think>"]] + list(b"Plan.")
                       + [tok.special_tokens["</think>"]] + list(content.encode())
                       + [tok.special_tokens["<tool_call>"]] + list(body.encode())
                       + [tok.special_tokens["</tool_call>"]])
                parsed = parse_assistant_response_ids(ids, tok, tools=tools)
                self.assertEqual(parsed, {"reasoning_content": "Plan.",
                                          "content": "Text" if content else None,
                                          "tool_calls": [expected_call]})
                stream = Qwen4OutputStream(tok, in_reasoning=True, tools=tools, hidden_ids=())
                events = []
                for token in ids[1:]:
                    events.extend(stream.feed_token(token))
                events.extend(stream.flush())
                self.assertEqual("".join(v for k, v in events if k == "reasoning"), "Plan.")
                self.assertEqual("".join(v for k, v in events if k == "content"), "Text" if content else "")
                self.assertEqual([v for k, v in events if k == "tool_call"], [expected_call])
                self.assertEqual(stream.tool_calls, 1)


if __name__ == "__main__":
    unittest.main()
