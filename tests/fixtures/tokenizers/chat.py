"""Writes reference results of transformers for the chat templates in test_tokenizer:

    python chat.py                                          the templates in this file
    python chat.py out.json chat_template.jinja|tokenizer_config.json ...   those of models
"""
import json
import os
import sys
from transformers.utils.chat_template_utils import render_jinja_template

TEMPLATES = {
    "chatml": "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}"
              "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}",
    "blocks": """{{- bos_token }}
{%- if messages[0].role == 'system' %}
    {%- set system = messages[0].content | trim %}
    {%- set rest = messages[1:] %}
{%- else %}
    {%- set system = '' %}
    {%- set rest = messages %}
{%- endif %}
{%- for m in rest %}
    {%- if (m['role'] == 'user') != (loop.index0 % 2 == 0) %}
        {{- raise_exception('Roles must alternate') }}
    {%- endif %}
    {%- if loop.first and system %}
        {{- '[INST] <<SYS>>\\n' + system + '\\n<</SYS>>\\n\\n' + m.content | trim + ' [/INST]' }}
    {%- elif m.role == 'user' %}
        {{- '[INST] ' ~ m.content | trim ~ ' [/INST]' }}
    {%- else %}
        {%- generation %}{{ ' ' + m.content + eos_token }}{% endgeneration %}
    {%- endif %}
{%- endfor %}
""",
    "tools": """{%- macro describe(tool, depth=1) %}
{{ '#' * depth }} {{ tool.function.name }}: {{ tool.function.description | default('no description') }}
{{ tool | tojson(indent=2) }}
{%- endmacro %}
{%- set ns = namespace(count=0, last=none) %}
{% if tools %}
You have {{ tools | length }} tools.
{% for tool in tools %}
{{ describe(tool, depth=2) }}
{% endfor %}
{% endif %}
{% for m in messages %}
    {% set ns.count = ns.count + 1 %}
{{ ns.count }}. {{ m.role | upper }}{% if m.tool_calls is defined and m.tool_calls %}
{% for call in m.tool_calls %}
<call>{{ {"name": call.function.name, "arguments": call.function.arguments} | tojson }}</call>
{% endfor %}
{% endif %}
{% if m.content is string %}{{ m.content }}{% elif m.content is iterable %}{% for part in m.content %}{% if part.type == 'text' %}{{ part.text }}{% else %}<{{ part.type }}>{% endif %}{% endfor %}{% endif %}

{% endfor %}
{% if enable_thinking is defined and not enable_thinking %}<think></think>{% endif %}
{{- 'x' ~ none }}{{ none }}{{ missing }}
{%- if documents %}{{ documents | map(attribute='title') | join(', ') }}{% endif %}
""",
}
TEMPLATES["values"] = """{%- set ns = namespace(ids=['a']) %}
{%- for m in messages %}
{{ m.content }}|{{ [m.role, none, 1.5, true] }}|{{ {'k': m.role} }}|{% if true %}{{ [1, 'x'] }}{% endif %}
{{ m.missing in ns.ids }} {{ m.missing not in ns.ids }} {{ m.role in ns.ids }}
{%- if m.content is string %}
{{ m.content | length }} {{ m.content[0] }} {{ m.content[-1] }} {{ m.content[:4] }} {{ m.content[2:] }} {{ m.content[::-1] }} {{ m.content[99] }}
{%- for c in m.content %}{{ c }}.{% endfor %}
{%- for c in m.content | selectattr('type', 'equalto', 'text') %}never{% endfor %}
{{ m.content | list | length }} {{ m.content | first }}{{ m.content | last }}
{%- endif %}
{%- endfor %}
"""
SPECIAL = dict(bos_token="<s>", eos_token="</s>")
WEATHER = dict(type="function", function=dict(name="get_weather", description="Gets the weather: “now”", parameters=dict(
    type="object", properties=dict(city=dict(type="string"), days=dict(type="integer", minimum=1)), required=["city"])))
CHATS = [
    dict(messages=[dict(role="user", content="Hello 你好 <b>&\"'")]),
    dict(messages=[dict(role="user", content="Hello")], add_generation_prompt=True),
    dict(messages=[dict(role="system", content=" Be brief. \n"), dict(role="user", content="  2+2?\n"), dict(role="assistant", content="4"), dict(role="user", content="And 3+3?")],
         add_generation_prompt=True),
    dict(messages=[dict(role="user", content="Tell a story"), dict(role="assistant", content="Once upon a time ")], continue_final_message=True),
    dict(messages=[dict(role="assistant", content="wrong order"), dict(role="assistant", content="twice")]),
    dict(messages=[dict(role="user", content=[dict(type="image"), dict(type="text", text="What is this?")])], variables=dict(enable_thinking=False)),
    dict(messages=[dict(role="user", content="Weather?"),
                   dict(role="assistant", content="", tool_calls=[dict(type="function", function=dict(name="get_weather", arguments=dict(city="臺北", days=2, ok=True, x=None, f=1.5)))]),
                   dict(role="tool", name="get_weather", content="{\"temp\": 21}")],
         tools=[WEATHER], add_generation_prompt=True, documents=[dict(title="A", text="a"), dict(title="B", text="b")], variables=dict(enable_thinking=True)),
    # As the OpenAI API writes it.
    dict(messages=[dict(role="user", content="Weather?"),
                   dict(role="assistant", content=None, tool_calls=[dict(id="call_1", type="function", function=dict(name="get_weather", arguments=dict(city="Taipei")))]),
                   dict(role="tool", tool_call_id="call_1", name="get_weather", content="21")],
         tools=[WEATHER], add_generation_prompt=True),
]


def render(template, special, chat):
    chat = dict(chat)
    variables = chat.pop("variables", {})
    try:
        out, _ = render_jinja_template(conversations=[chat.pop("messages")], tools=chat.pop("tools", None), documents=chat.pop("documents", None),
                                       chat_template=template, **chat, **special, **variables)
        return out[0]
    except Exception:
        return None


# Adding a list or None to a string is an error in Python, but not in the engine of the library.
LENIENT = ("message['role'] + '\n' + message['content']",)


sets = []
if len(sys.argv) > 2:
    for path in sys.argv[2:]:
        text, special = open(path, encoding="utf-8").read(), dict(SPECIAL)
        if path.endswith(".json"):
            config = json.loads(text)
            text = config.get("chat_template")
            if not isinstance(text, str):
                continue
            special = {k: v if isinstance(v, str) else v["content"] for k, v in config.items() if k.endswith("_token") and isinstance(v, (str, dict))}
        sets.append((path, text, special))
else:
    sets = [(name, text, SPECIAL) for name, text in TEMPLATES.items()]
out = [dict(name=name, template=text, special=special, cases=[dict(**chat, text=render(text, special, chat)) for chat in CHATS if not (name == "values" and "continue_final_message" in chat)  # its marker would be printed too
             and not (any(x in text for x in LENIENT) and not all(isinstance(m["content"], str) for m in chat["messages"]))]) for name, text, special in sets]
path = sys.argv[1] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=True, separators=(",", ":"))
