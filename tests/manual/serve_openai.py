"""Uses a running `tfcpp serve` through the Python SDK of OpenAI:

    pip install openai
    python tests/manual/serve_openai.py http://localhost:8000/v1 --chat <model with tools and reasoning> --embed <model>
        --see <model> --picture cats.jpg   --listen <model> --audio jfk.wav   --speak <model> --voice af_heart
"""
import argparse, base64, io, json, sys, threading, time, wave
from openai import OpenAI, NotFoundError, BadRequestError

parser = argparse.ArgumentParser()
parser.add_argument("url")
for option in ("--chat", "--embed", "--see", "--picture", "--listen", "--audio", "--speak", "--voice"):
    parser.add_argument(option)
args = parser.parse_args()
client = OpenAI(base_url=args.url, api_key="none", max_retries=0)
model = args.chat
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather in a city", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
no_thoughts = {"chat_template_kwargs": {"enable_thinking": False}}


def ask(messages, **options):
    return client.chat.completions.create(model=model, messages=messages, temperature=0, **options)


def check(name, good, seen=""):
    print("ok  " if good else "FAIL", name, seen)
    check.failed |= not good


check.failed = False
check("models", {args.chat, args.embed, args.see, args.listen, args.speak} - {None} <= {m.id for m in client.models.list()})


if model:
    # A chat goes on without reading its beginning again.
    chat = [{"role": "user", "content": "My name is Ada, and I am planning a trip. " + "I like trains, museums and quiet places. " * 12 + "Reply with one short sentence."}]
    first = ask(chat, extra_body=no_thoughts)
    chat += [first.choices[0].message.model_dump(exclude_none=True), {"role": "user", "content": "What is my name?"}]
    second = ask(chat, extra_body=no_thoughts)
    check("chat", "Ada" in second.choices[0].message.content, second.choices[0].message.content)
    check("cache", second.usage.prompt_tokens_details.cached_tokens > 10, second.usage.prompt_tokens_details)

    streamed = list(ask(chat, stream=True, stream_options={"include_usage": True}, extra_body=no_thoughts))
    text = "".join(c.choices[0].delta.content or "" for c in streamed if c.choices)
    check("stream", text == second.choices[0].message.content and streamed[-1].usage.completion_tokens == second.usage.completion_tokens)

    thoughts = ask([{"role": "user", "content": "What is 2+3?"}], max_tokens=600, extra_body={"chat_template_kwargs": {"enable_thinking": True}}).choices[0]
    check("reasoning", bool(getattr(thoughts.message, "reasoning_content", "")), (thoughts.finish_reason, thoughts.message.content[:60]))

    # A call of a tool, its result, and the answer, streamed or not
    question = [{"role": "user", "content": "What is the weather in Taipei now?"}]
    called = ask(question, tools=tools, extra_body=no_thoughts).choices[0]
    call = called.message.tool_calls[0] if called.message.tool_calls else None
    check("tool call", bool(call) and called.finish_reason == "tool_calls" and json.loads(call.function.arguments) == {"city": "Taipei"}, call and call.function)
    if call:
        parts = [c.choices[0] for c in ask(question, tools=tools, stream=True, extra_body=no_thoughts)]
        calls = [t for p in parts for t in p.delta.tool_calls or []]
        check("tool call, streamed", len(calls) == 1 and calls[0].function == type(calls[0].function)(**call.function.model_dump()) and parts[-1].finish_reason == "tool_calls")
        answer = ask(question + [called.message.model_dump(exclude_none=True), {"role": "tool", "tool_call_id": call.id, "content": '{"temperature": 31, "sky": "rain"}'}], tools=tools, extra_body=no_thoughts)
        check("tool result", "31" in answer.choices[0].message.content, answer.choices[0].message.content[:80])

    schema = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"], "additionalProperties": False}
    person = json.loads(ask([{"role": "user", "content": "Bob is 42 years old. Give name and age as JSON."}], response_format={"type": "json_schema", "json_schema": {"name": "person", "strict": True, "schema": schema}}).choices[0].message.content)
    check("json_schema", person == {"name": "Bob", "age": 42}, person)
    check("completions", len(client.completions.create(model=model, prompt="The capital of France is", max_tokens=5, temperature=0).choices[0].text) > 0)

    # The same with the Responses API
    respond = lambda **options: client.responses.create(model=model, temperature=0, extra_body=no_thoughts, **options)
    one = respond(input="My name is Ada, and I like trains, museums and quiet places. Reply with one short sentence.", instructions="You are a friendly guide.")
    two = respond(input="What is my name?", instructions="You are a friendly guide.", previous_response_id=one.id)
    check("responses", "Ada" in two.output_text and two.status == "completed", (one.output_text, two.output_text))
    check("responses, retrieve and delete", client.responses.retrieve(two.id).output_text == two.output_text and client.responses.delete(two.id) is None)
    with client.responses.stream(model=model, input="What is 2+3?", temperature=0, max_output_tokens=600, extra_body={"chat_template_kwargs": {"enable_thinking": True}}) as stream:
        kinds = [event.type for event in stream]
        final = stream.get_final_response()
    check("responses, streamed", [o.type for o in final.output] == ["reasoning", "message"] and "response.reasoning_text.delta" in kinds and "5" in final.output_text, (final.output_text[:50], final.usage.output_tokens_details))
    flat = [{"type": "function", **tools[0]["function"], "strict": None}]
    asked = respond(input="What is the weather in Taipei now?", tools=flat)
    called = [o for o in asked.output if o.type == "function_call"]
    check("responses, tool call", len(called) == 1 and json.loads(called[0].arguments) == {"city": "Taipei"}, called)
    if called:
        told = respond(input=[{"type": "function_call_output", "call_id": called[0].call_id, "output": '{"temperature": 31, "sky": "rain"}'}], tools=flat, previous_response_id=asked.id)
        check("responses, tool result", "31" in told.output_text, told.output_text[:80])
        kept = [{"role": "user", "content": "What is the weather in Taipei now?"}] + [o.model_dump(exclude_none=True) for o in asked.output] + [{"type": "function_call_output", "call_id": called[0].call_id, "output": "31 degrees"}]
        check("responses, without the store", "31" in respond(input=kept, tools=flat, store=False).output_text)
    shaped = respond(input="Bob is 42 years old. Give name and age as JSON.", text={"format": {"type": "json_schema", "name": "person", "schema": schema}})
    check("responses, json_schema", json.loads(shaped.output_text) == {"name": "Bob", "age": 42}, shaped.output_text)
    check("responses, cut", respond(input="Write a long story.", max_output_tokens=5).incomplete_details.reason == "max_output_tokens")

    # Two clients at a time, and one that leaves
    long = [{"role": "user", "content": "Write a very long story about a dragon."}]
    leaving = ask(long, stream=True, max_tokens=2000, extra_body=no_thoughts)
    for _, _chunk in zip(range(5), leaving):
        pass
    results = []
    threads = [threading.Thread(target=lambda: results.append(ask([{"role": "user", "content": "Say hi"}], max_tokens=5, extra_body=no_thoughts))) for _ in range(3)]
    start = time.time()
    leaving.close()
    [t.start() for t in threads]
    [t.join() for t in threads]
    check("cancel, and wait in line", len(results) == 3 and time.time() - start < 5, f"{time.time() - start:.1f} s")

    for name, error, options in (("unknown model", NotFoundError, {"model": "nope"}), ("bad value", BadRequestError, {"model": model, "top_p": 7}), ("bad value, streamed", BadRequestError, {"model": model, "n": 2, "stream": True})):
        try:
            client.chat.completions.create(messages=chat, **options)
            check(name, False)
        except error as e:
            check(name, True, e.message[:90])

if args.embed:
    vectors = [d.embedding for d in client.embeddings.create(model=args.embed, input=["A man is eating food.", "Someone eats a meal.", "The stock market fell."]).data]  # base64
    plain = client.embeddings.create(model=args.embed, input="A man is eating food.", encoding_format="float").data[0].embedding
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    check("embeddings", dot(vectors[0], vectors[1]) > dot(vectors[0], vectors[2]) and abs(dot(vectors[0], plain) - 1) < 1e-3, f"{dot(vectors[0], vectors[1]):.3f} {dot(vectors[0], vectors[2]):.3f}")

if args.see:
    picture = "data:image/jpeg;base64," + base64.b64encode(open(args.picture, "rb").read()).decode()
    looks = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": picture}}, {"type": "text", "text": "Describe this image in one sentence."}]}]
    seen = client.chat.completions.create(model=args.see, messages=looks, temperature=0, max_tokens=60, extra_body=no_thoughts)
    check("image", bool(seen.choices[0].message.content), seen.choices[0].message.content[:100])
    looks += [{"role": "assistant", "content": seen.choices[0].message.content}, {"role": "user", "content": "How many animals are there?"}]
    more = client.chat.completions.create(model=args.see, messages=looks, temperature=0, max_tokens=30, extra_body=no_thoughts)
    check("image, next turn", more.usage.prompt_tokens_details.cached_tokens > 50, (more.choices[0].message.content[:60], more.usage.prompt_tokens_details.cached_tokens))
    looked = client.responses.create(model=args.see, temperature=0, max_output_tokens=60, extra_body=no_thoughts,
                                     input=[{"role": "user", "content": [{"type": "input_image", "image_url": picture, "detail": "auto"}, {"type": "input_text", "text": "Describe this image in one sentence."}]}])
    check("responses, image", looked.output_text == seen.choices[0].message.content, looked.output_text[:80])
    try:
        client.chat.completions.create(model=args.see, messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://localhost/secret"}}]}])
        check("no fetching", False)
    except BadRequestError as e:
        check("no fetching", True, e.message[:90])

if args.listen:
    listen = client.audio.transcriptions.create
    heard = listen(model=args.listen, file=open(args.audio, "rb")).text
    check("transcription", len(heard) > 10, heard[:100])
    check("transcription, text", listen(model=args.listen, file=open(args.audio, "rb"), response_format="text").strip() == heard)
    detailed = listen(model=args.listen, file=open(args.audio, "rb"), response_format="verbose_json")
    check("transcription, verbose", detailed.duration > 1 and detailed.segments[-1].end <= detailed.duration + 0.5, detailed.segments[0])
    events = list(listen(model=args.listen, file=open(args.audio, "rb"), stream=True))
    check("transcription, streamed", events[-1].type == "transcript.text.done" and "".join(e.delta for e in events[:-1]).strip() == events[-1].text)

if args.speak:
    said = client.audio.speech.create(model=args.speak, voice=args.voice or "default", input="The weather is nice today.", response_format="wav").read()
    with wave.open(io.BytesIO(said)) as w:
        check("speech", w.getnframes() / w.getframerate() > 0.8, f"{w.getnframes() / w.getframerate():.1f} s")
    text = "This is a sentence that is here to make the text long. " * 12
    begin, first, size = time.time(), None, 0
    with client.audio.speech.with_streaming_response.create(model=args.speak, voice=args.voice or "default", input=text, response_format="pcm") as response:
        for part in response.iter_bytes():
            first = first or time.time() - begin
            size += len(part)
    check("speech, streamed", first < (time.time() - begin) * 0.8, f"first after {first:.2f} s, all {size / 48000:.0f} s of audio after {time.time() - begin:.2f} s")
    if args.listen:
        check("speech, heard", "weather is nice" in listen(model=args.listen, file=("said.wav", said)).text.lower())
sys.exit(check.failed)
