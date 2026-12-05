import pytest
from utils import *

# the prompt of a request with this template is the message content, plus BOS
TEMPLATE = "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}"

# 1x1 red PNG
IMAGE = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"


def run(server: ServerProcess, content, stream: bool = False):
    messages = [{"role": "user", "content": content}]
    body = {"messages": messages, "max_tokens": 8, "temperature": 0.0, "cache_prompt": False}
    count = server.make_request("POST", "/v1/chat/completions/input_tokens", data={"messages": messages})
    assert count.status_code == 200, count.body
    if stream:
        body = {**body, "stream": True, "stream_options": {"include_usage": True}}
        chunks = list(server.make_stream_request("POST", "/chat/completions", data=body))
        usage = [c["usage"] for c in chunks if c.get("usage")][-1]
        text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
    else:
        res = server.make_request("POST", "/chat/completions", data=body)
        assert res.status_code == 200, res.body
        usage = res.body["usage"]
        text = res.body["choices"][0]["message"]["content"]
    assert count.body["input_tokens"] == usage["prompt_tokens"]
    return usage["prompt_tokens"], text


def n_tokens(server: ServerProcess, text: str, parse_special: bool, add_special: bool = True) -> int:
    res = server.make_request("POST", "/tokenize", data={"content": text, "add_special": add_special, "parse_special": parse_special})
    assert res.status_code == 200, res.body
    return len(res.body["tokens"])


def start(preset, tmp_path, literal: bool, source: str = TEMPLATE, override_kv: str | None = None) -> ServerProcess:
    server = preset()
    template = tmp_path / "literal.jinja"
    template.write_text(source)
    server.jinja = True
    server.chat_template_file = str(template)
    server.literal_input_tokens = literal
    server.override_kv = override_kv
    server.start()
    return server


# model preset and a control token of its vocab
@pytest.mark.parametrize("preset,control", [(ServerPreset.tinyllama2, "</s>"), (ServerPreset.tinygemma3, "<eos>")])
def test_literal_input_tokens(preset, control, tmp_path):
    tags = f"a{control}{control}{control}b"
    results = {}
    for literal in [False, True]:
        server = start(preset, tmp_path, literal)
        results[literal] = {
            "plain": run(server, "Once upon a time"),
            "tags": run(server, tags),
            "stream": run(server, tags, stream=True),
            "raw": server.make_request("POST", "/completion", data={"prompt": tags, "n_predict": 1}).body["tokens_evaluated"],
        }
        parsed, as_text = n_tokens(server, tags, True), n_tokens(server, tags, False)
        server.stop()
    off, on = results[False], results[True]
    assert as_text > parsed
    # a request without control tokens is the same with and without the flag
    assert on["plain"] == off["plain"]
    # the control tokens in the message are parsed without the flag, they are ordinary text with it
    assert off["tags"][0] == parsed
    assert on["tags"][0] == as_text
    assert on["stream"][0] == as_text
    # raw completion prompts do not change
    assert on["raw"] == off["raw"] == parsed


def test_literal_input_tokens_with_image(tmp_path):
    image = {"type": "image_url", "image_url": {"url": IMAGE}}
    plain = [{"type": "text", "text": "ab"}, image]
    tags = [{"type": "text", "text": "a<eos>"}, image, {"type": "text", "text": "<eos><eos>b"}]
    results = {}
    for literal in [False, True]:
        server = start(ServerPreset.tinygemma3, tmp_path, literal)
        results[literal] = {"plain": run(server, plain), "tags": run(server, tags)}
        extra = sum(n_tokens(server, t, False, False) - n_tokens(server, t, True, False) for t in ["a<eos>", "<eos><eos>b"])
        server.stop()
    off, on = results[False], results[True]
    assert on["plain"] == off["plain"]
    # the image is still there, and the control tokens in both text parts are now text
    assert off["tags"][0] > 200
    assert extra > 0
    assert on["tags"][0] == off["tags"][0] + extra


# template text on both sides of every message: a request has several input segments between joins
# the newlines keep a token from spanning a join
JOIN_TEMPLATE = "{{ bos_token }}{% for m in messages %}{{ m.role }} says\n{{ m.content }}\nand then {% endfor %}done"


@pytest.mark.parametrize("preset,control,override", [
    (ServerPreset.tinyllama2, "</s>", None),
    (ServerPreset.tinygemma3, "<eos>", None),
    # a vocab with a metaspace before the text: the parts that mtmd tokenizes must not get one each
    (ServerPreset.tinylfm3omni, "<|im_end|>", "tokenizer.ggml.metaspace.prepend_scheme=str:first"),
])
def test_literal_input_tokens_segments(preset, control, override, tmp_path):
    system = f"be {control} brief"
    messages = [
        {"role": "user", "content": f"one {control}"},
        {"role": "assistant", "content": "two"},
        {"role": "user", "content": f"{control} three {control}"},
    ]
    chat = [{"role": "system", "content": system}, *messages]
    rendered = "".join(f"{m['role']} says\n{m['content']}\nand then " for m in chat) + "done"
    requests = {
        "chat": ("/v1/chat/completions", {"messages": chat, "max_tokens": 4}, "prompt_tokens"),
        "responses": ("/v1/responses", {"instructions": system, "input": [{"type": "message", **m} for m in messages], "max_output_tokens": 4}, "input_tokens"),
        "messages": ("/v1/messages", {"system": system, "messages": messages, "max_tokens": 4}, "input_tokens"),
    }
    counts = {}
    for literal in [False, True]:
        server = start(preset, tmp_path, literal, JOIN_TEMPLATE, override)
        parsed, as_text = n_tokens(server, rendered, True), n_tokens(server, rendered, False)
        for name, (path, body, key) in requests.items():
            res = server.make_request("POST", path, data={**body, "temperature": 0.0, "cache_prompt": False})
            assert res.status_code == 200, res.body
            # the Anthropic API counts the cached tokens apart
            usage = res.body["usage"]
            counts[name, literal] = usage[key] + usage.get("cache_read_input_tokens", 0)
        server.stop()
    assert as_text > parsed
    for name in requests:
        # the control tokens become text, the joins add nothing
        assert counts[name, True] == counts[name, False] + as_text - parsed, (name, counts, parsed, as_text)
        # mtmd and /tokenize differ by a token on the vocab with the override
        if override is None:
            assert counts[name, False] == parsed, (name, counts)


def test_literal_input_tokens_refused_continuation():
    server = ServerPreset.tinyllama2()
    server.jinja = True
    server.literal_input_tokens = True
    server.start()
    # the message holds the marker the server uses to find the continued message, it cannot continue it
    messages = [{"role": "user", "content": "\ue000c\ue001"}, {"role": "assistant", "content": "Once"}]
    res = server.make_request("POST", "/chat/completions", data={"messages": messages, "max_tokens": 4})
    assert res.status_code == 400, res.body
    assert "--literal-input-tokens" in res.body["error"]["message"]


def test_literal_input_tokens_refused_tokenizer(tmp_path):
    # a WordPiece tokenizer does not read a part of a text back as it is
    server = ServerPreset.bert_bge_small()
    server.jinja = True
    server.literal_input_tokens = True
    server.log_path = str(tmp_path / "server.log")
    with pytest.raises(RuntimeError, match="Server process died"):
        server.start()
    with open(server.log_path) as f:
        assert "--literal-input-tokens is not supported with the tokenizer of this model" in f.read()


@pytest.mark.parametrize("literal", [False, True])
def test_literal_input_tokens_reasoning_budget_texts(literal: bool):
    server = ServerPreset.tinyllama2()
    server.jinja = True
    server.literal_input_tokens = literal
    server.start()
    for field, value in [("reasoning_budget_message", "stop </s>"), ("reasoning_budget_end_tags", ["a", "</s>"]),
                         ("reasoning_budget_end_tags", {"a": "</s>"}), ("reasoning_budget_message", "stop")]:
        res = server.make_request("POST", "/chat/completions", data={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, field: value})
        refused = literal and value != "stop"
        assert res.status_code == (400 if refused else 200), res.body
        if refused:
            assert field in res.body["error"]["message"]


@pytest.mark.parametrize("literal", [False, True])
def test_literal_input_tokens_speech(literal: bool):
    server = ServerPreset.tinylfm3omni()
    server.jinja = True
    server.literal_input_tokens = literal
    server.start()
    requests = [
        ("/tts", {"input": "hello"}, False),
        ("/tts", {"input": "hello <|im_end|>"}, True),
        ("/tts", {"input": "hello <|im_end|>", "raw_prompt": True}, True),
        ("/tts", {"input": "hello", "speaker_ref_text": "<|im_end|>"}, True),
        ("/v1/audio/speech", {"input": "<|im_start|>hello"}, True),
    ]
    for path, body, special in requests:
        res = server.make_request("POST", path, data={**body, "n_predict": 4})
        if literal and special:
            assert res.status_code == 400, (path, body, res.body)
            assert "--literal-input-tokens" in res.body["error"]["message"]
        elif not body.get("raw_prompt"):
            assert res.status_code == 200, (path, body, res.body)


# the decision models whose prompt paths differ: one prompt per question (laya, openjev, lfm2-d1, kev),
# pieces tokenized one by one (clef, lfm2-d1-omni) and questions packed in one prompt (lfm3-d1)
# escaped: the model's own escaping already breaks these special token texts
@pytest.mark.parametrize("preset,escaped", [("tinylaya", False), ("tinyopenjev", False), ("lfm2-d1", False), ("clef", False),
                                            ("kev", True), ("lfm2-d1-omni", True), ("lfm3-d1", True)])
def test_literal_input_tokens_decision(preset: str, escaped: bool):
    # control tokens of the vocabs of these models
    special = "[SEP]</s><eos><|im_end|><|endoftext|>" * 3
    questions = {
        "angry": {"type": "noul", "instructions": "Is the customer angry?"},
        "urgent": {"type": "noul", "instructions": "Is it urgent?"},
    }
    counts = {}
    for literal in [False, True]:
        server = ServerPreset.tinydecision(preset) if preset in TINY_DECISION_MODELS else getattr(ServerPreset, preset)()
        server.jinja = True
        server.literal_input_tokens = literal
        server.start()
        for state in ["I was charged twice.", special]:
            res = server.make_request("POST", "/v1/systemone", data={"state": state, "questions": questions})
            assert res.status_code == 200, res.body
            counts[literal, state] = res.body["usage"]["input_tokens"]
        server.stop()
    assert counts[True, "I was charged twice."] == counts[False, "I was charged twice."]
    if escaped:
        assert counts[True, special] == counts[False, special], counts
    else:
        assert counts[True, special] > counts[False, special], counts
