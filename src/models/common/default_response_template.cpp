#include "models/common/default_response_template.h"

namespace transformers {

namespace {

struct Entry {
    std::initializer_list<const char *> model_types;
    const char *                        response_template;
};

// From `transformers serve` (cli/serving/utils.py)
const Entry kTemplates[] = {
    { { "qwen2", "qwen2_moe", "qwen2_vl", "qwen2_5_vl", "qwen3", "qwen3_moe", "qwen3_next", "qwen3_vl", "qwen3_vl_moe" },
      R"json({
        "defaults": {
          "role": "assistant"
        },
        "start_anchor": "<|im_start|>assistant\n",
        "fields": {
          "reasoning_content": {
            "open": "<think>",
            "close": "</think>",
            "content": "text"
          },
          "tool_calls": {
            "open_pattern": "\\s*<tool_call>",
            "close": "</tool_call>",
            "repeats": true,
            "content": "json",
            "transform": {
              "type": "function",
              "function": "{content}"
            }
          },
          "content": {
            "close_pattern": "\\s*(?:<\\|im_end\\|>|<\\|endoftext\\|>|<\\|eot_id\\|>)",
            "content": "text"
          }
        }
      })json" },
    { { "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text" },
      R"json({
        "defaults": {
          "role": "assistant"
        },
        "start_anchor": "<|im_start|>assistant\n",
        "fields": {
          "reasoning_content": {
            "open": "<think>",
            "close": "</think>",
            "content": "text"
          },
          "tool_calls": {
            "open_pattern": "\\s*<tool_call>\\s*<function=(?P<name>[^>\\n]+)>",
            "close_pattern": "</function>\\s*</tool_call>",
            "repeats": true,
            "content": "xml-inline",
            "content_args": {
              "tag_pattern": "<parameter=(?P<key>[^>\\n]+)>\\s*(?P<value>.*?)\\s*</parameter>"
            },
            "transform": {
              "type": "function",
              "function": {
                "name": "{name}",
                "arguments": "{content}"
              }
            }
          },
          "content": {
            "close_pattern": "\\s*(?:<\\|im_end\\|>|<\\|endoftext\\|>)",
            "content": "text"
          }
        }
      })json" },
    { { "gemma4" },
      R"json({
        "defaults": {
          "role": "assistant"
        },
        "start_anchor": [
          "<|turn>model\n",
          "<tool_response|>"
        ],
        "fields": {
          "reasoning_content": {
            "open": "<|channel>thought\n",
            "close": "<channel|>",
            "content": "text"
          },
          "tool_calls": {
            "open_pattern": "<\\|tool_call>call:(?P<name>\\w+)",
            "close": "<tool_call|>",
            "repeats": true,
            "content": "json",
            "content_args": {
              "unquoted_keys": true,
              "string_delims": [
                [
                  "<|\"|>",
                  "<|\"|>"
                ]
              ]
            },
            "transform": {
              "type": "function",
              "function": {
                "name": "{name}",
                "arguments": "{content}"
              }
            }
          },
          "content": {
            "close": [
              "<turn|>",
              "<|tool_response>",
              "<eos>"
            ],
            "content": "text"
          }
        }
      })json" },
};

} // namespace

std::string default_response_template(const ModelContext & context) {
    for (const auto & entry : kTemplates) {
        if (context.has_type(entry.model_types)) return entry.response_template;
    }
    return {};
}

} // namespace transformers
