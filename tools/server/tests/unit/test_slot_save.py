import pytest
from utils import *
import base64
import requests
import shutil
import struct
import threading

# sequence state file: magic(4) version(4) payload_size(4), then payload_size llama_token words
STATE_FILE_HEADER_SIZE = 12

server = ServerPreset.tinyllama2()

@pytest.fixture(autouse=True)
def create_server(tmp_path):
    global server
    server = ServerPreset.tinyllama2()
    server.slot_save_path = str(tmp_path)
    server.temperature = 0.0


def test_slot_save_restore():
    global server
    server.start()

    # First prompt in slot 1 should be fully processed
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert match_regex("(Whiskers|Flana)+", res.body["content"])
    assert res.body["timings"]["prompt_n"] == 21  # all tokens are processed

    # Save state of slot 1
    res = server.make_request("POST", "/slots/1?action=save", data={
        "filename": "slot1.bin",
    })
    assert res.status_code == 200
    assert res.body["n_saved"] == 84
    slot_file = os.path.join(server.slot_save_path, "slot1.bin")
    assert res.body["n_written"] == os.path.getsize(slot_file)

    # Since we have cache, this should only process the last tokens
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert match_regex("(Jack|said)+", res.body["content"])
    assert res.body["timings"]["prompt_n"] == 6  # only different part is processed

    # Loading the saved cache into slot 0
    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "slot1.bin",
    })
    assert res.status_code == 200
    assert res.body["n_restored"] == 84
    assert res.body["n_read"] == os.path.getsize(slot_file)

    # Since we have cache, slot 0 should only process the last tokens
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany?",
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert match_regex("(Jack|said)+", res.body["content"])
    assert res.body["timings"]["prompt_n"] == 6  # only different part is processed

    # For verification that slot 1 was not corrupted during slot 0 load, same thing should work
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert match_regex("(Jack|said)+", res.body["content"])
    assert res.body["timings"]["prompt_n"] == 1


def test_slot_restore_legacy_token_list():
    global server
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/1?action=save", data={
        "filename": "slot_legacy.bin",
    })
    assert res.status_code == 200
    assert res.body["n_saved"] == 84

    # rewrite the token payload into a plain token list, as written by servers that predate the packed server_tokens format
    path = os.path.join(server.slot_save_path, "slot_legacy.bin")
    with open(path, "rb") as f:
        data = bytearray(f.read())

    # the payload written by this server starts with a packed header: LLAMA_TOKEN_NULL(4) version(4) n_tokens(4)
    packed_header_size = 12

    payload_size = struct.unpack_from("=I", data, STATE_FILE_HEADER_SIZE - 4)[0]
    payload_end = STATE_FILE_HEADER_SIZE + payload_size * 4
    n_tokens = struct.unpack_from("=I", data, STATE_FILE_HEADER_SIZE + 8)[0]
    assert n_tokens == 84

    tokens_start = STATE_FILE_HEADER_SIZE + packed_header_size
    data = data[:STATE_FILE_HEADER_SIZE] + data[tokens_start:tokens_start + n_tokens * 4] + data[payload_end:]
    struct.pack_into("=I", data, STATE_FILE_HEADER_SIZE - 4, n_tokens)

    with open(path, "wb") as f:
        f.write(data)

    # the plain token list must restore, and the restored KV must be reusable
    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "slot_legacy.bin",
    })
    assert res.status_code == 200
    assert res.body["n_restored"] == 84

    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany?",
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["prompt_n"] == 6  # only the different part is processed


# the slot file carries the live draft state: a restored slot drafts like a slot that was never saved
def test_slot_restore_draft_state():
    global server
    server.model_draft_hf_repo = server.model_hf_repo
    server.spec_type = "draft-simple"
    server.start()

    prompt = "What is the capital of France?"
    turn = {}
    for id_slot in [0, 1]:
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "n_predict": 16,
            "id_slot": id_slot,
            "cache_prompt": True,
        })
        assert res.status_code == 200
        turn[id_slot] = res.body["content"]
    assert turn[0] == turn[1]

    res = server.make_request("POST", "/slots/0?action=save", data={
        "filename": "draft_slot0.bin",
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=erase")
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "draft_slot0.bin",
    })
    assert res.status_code == 200

    timings = {}
    for id_slot in [0, 1]:
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt + turn[id_slot] + " And",
            "n_predict": 32,
            "id_slot": id_slot,
            "cache_prompt": True,
        })
        assert res.status_code == 200
        timings[id_slot] = res.body["timings"]

    assert timings[0]["prompt_n"] == timings[1]["prompt_n"]
    assert timings[0]["draft_n_accepted"] > 0
    assert timings[0]["draft_n"]          == timings[1]["draft_n"]
    assert timings[0]["draft_n_accepted"] == timings[1]["draft_n_accepted"]


@pytest.mark.parametrize("n_cut", [1, 4096, None])  # None: cut the file in half
def test_slot_restore_truncated_file(n_cut):
    # a truncated (e.g. half-written) save file must be rejected with an error, never abort the server
    global server
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/1?action=save", data={
        "filename": "slot_full.bin",
    })
    assert res.status_code == 200

    path = os.path.join(server.slot_save_path, "slot_full.bin")
    with open(path, "rb") as f:
        data = f.read()
    cut = len(data) // 2 if n_cut is None else n_cut
    with open(os.path.join(server.slot_save_path, "slot_cut.bin"), "wb") as f:
        f.write(data[:len(data) - cut])

    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "slot_cut.bin",
    })
    assert res.status_code == 400
    assert "Unable to restore slot" in res.body["error"]["message"]

    # the server is still alive and the slot is usable
    assert server.process.poll() is None
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200


def test_slot_save_failure_keeps_previous_file():
    # a save is written to the dot-file <dir>/.<file>.tmp and renamed over <file> only when complete:
    # a failed save must leave the previous good file untouched and restorable
    global server
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/1?action=save", data={"filename": "slot_atomic.bin"})
    assert res.status_code == 200
    path = os.path.join(server.slot_save_path, "slot_atomic.bin")
    tmp = os.path.join(server.slot_save_path, ".slot_atomic.bin.tmp")
    assert sorted(os.listdir(server.slot_save_path)) == ["slot_atomic.bin"]  # no temp left behind
    with open(path, "rb") as f:
        good = f.read()
    assert res.body["n_written"] == len(good)

    # change the slot so a second save would write different content
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany? Answer in one word.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    # block the temp file with a non-empty directory: the save cannot open it and must fail
    os.makedirs(os.path.join(tmp, "blocker"))
    res = server.make_request("POST", "/slots/1?action=save", data={"filename": "slot_atomic.bin"})
    assert res.status_code == 500
    assert "Unable to save slot" in res.body["error"]["message"]
    with open(path, "rb") as f:
        assert f.read() == good

    res = server.make_request("POST", "/slots/0?action=restore", data={"filename": "slot_atomic.bin"})
    assert res.status_code == 200
    assert res.body["n_read"] == len(good)


def test_slot_erase():
    global server
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert match_regex("(Whiskers|Flana)+", res.body["content"])
    assert res.body["timings"]["prompt_n"] == 21  # all tokens are processed

    # erase slot 1
    res = server.make_request("POST", "/slots/1?action=erase")
    assert res.status_code == 200

    # re-run the same prompt, it should process all tokens again
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert match_regex("(Whiskers|Flana)+", res.body["content"])
    assert res.body["timings"]["prompt_n"] == 21  # all tokens are processed


#
# Dawn's second QA execution pass (PR #88, TODO.md Findings 6 and 8 in
# home-infrastructure) flagged two real slot-save/restore gaps in production. The
# tests below reproduce each mechanism directly against this test harness and lock
# in the fix, so a recurrence is caught by CI instead of live QA again.
#

def test_slot_save_child_task_of_multi_completion_is_legible():
    # Finding 6: a save immediately after a real generation reported n_saved: 0 with
    # only a tiny, fixed-size (structurally-valid, no real KV payload) n_written --
    # indistinguishable from a genuinely empty/failed capture. Root-caused to
    # server_slot::release()'s is_child() branch, which deliberately wipes a CHILD
    # slot's prompt the instant it finishes on any n_cmpl > 1 ("n" in the OpenAI-compat
    # API) request -- "do not keep context of the child slots - the parent's context
    # is enough". This is correct, by-design behavior, not a bug to fix by changing
    # the cleanup -- the fix is making the outcome legible via the new `note` field.
    global server
    server.n_slots = 2
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "n_cmpl": 2,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert isinstance(res.body, list)
    assert len(res.body) == 2

    saw_parent = False
    saw_child = False
    for id_slot in range(2):
        save_res = server.make_request("POST", f"/slots/{id_slot}?action=save", data={
            "filename": f"cmpl_slot{id_slot}.bin",
        })
        assert save_res.status_code == 200
        if save_res.body["n_saved"] == 0:
            # the child slot: empty by design, and now explained
            assert "note" in save_res.body
            assert "child" in save_res.body["note"]
            saw_child = True
        else:
            # the parent slot: real content, no note needed
            assert save_res.body["n_saved"] > 0
            assert "note" not in save_res.body
            saw_parent = True
    assert saw_parent and saw_child


def test_slot_save_after_normal_completion_under_real_parallel():
    # Finding 6, test coverage item (b): a save immediately after a NORMAL (n_cmpl=1)
    # completion, under real --parallel > 1 concurrency, must still capture the
    # request's own real content -- guards against the (investigated and not
    # reproduced) hypothesis that a save could race a fresh request reusing the
    # just-freed slot on a multi-slot node.
    global server
    server.n_slots = 3
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    # /completion already returns only after the slot's own generation finished and
    # release() ran, so the slot is idle by the time we get here -- no polling needed.
    save_res = server.make_request("POST", "/slots/0?action=save", data={
        "filename": "normal_under_parallel.bin",
    })
    assert save_res.status_code == 200
    assert save_res.body["n_saved"] > 0  # must reflect the real request, not an empty slot
    assert "note" not in save_res.body


def test_slot_action_timeout_returns_error_instead_of_hanging():
    # Finding 8: a /slots save|restore request enters the same FIFO queue as ordinary
    # completions and, if deferred because its target slot is busy, has no bound on
    # how long it waits -- confirmed live to queue for 15+ minutes with no timeout, no
    # cancellation, and no feedback to the caller. --slot-action-timeout-ms bounds
    # this: once exceeded, the still-queued task is cancelled and the caller gets a
    # clear, distinct error instead of an indefinite hang.
    global server
    server.n_slots = 1  # single slot, easy to keep permanently busy
    # a real generation must clearly outlast the timeout below: the tiny test model stops at its
    # 2048-token training context after ~0.7 s on a GPU, so shift the context and keep going
    server.n_ctx = 8192
    server.n_predict = 6000
    server.enable_ctx_shift = True
    server.slot_action_timeout_ms = 500
    server.start()

    busy = {}
    def keep_slot_busy():
        r = server.make_request("POST", "/completion", data={
            "prompt": "Tell me a very long, very detailed story about dragons:",
            "n_predict": 6000,  # 12000 took more than 90 s on the arm64 CI runner under xdist (2026-10-17)
            "ignore_eos": True,  # the tiny model ends its story early otherwise
            "id_slot": 0,
        }, timeout=180)
        busy["status_code"] = r.status_code
    t = threading.Thread(target=keep_slot_busy)
    t.start()
    time.sleep(0.3)  # let the busy request actually start processing

    t_start = time.time()
    save_res = server.make_request("POST", "/slots/0?action=save", data={
        "filename": "should_time_out.bin",
    }, timeout=30)
    elapsed = time.time() - t_start

    assert save_res.status_code == 503
    assert "timed out" in save_res.body["error"]["message"].lower()
    assert elapsed < 10  # must fail fast (bounded by slot_action_timeout_ms), not hang

    # the cancelled save must not have disturbed the real, unrelated busy completion.
    # join timeout must exceed keep_slot_busy()'s own request timeout above (180s) --
    # it was previously 30s, tighter than the busy request's own 60s HTTP timeout, so
    # under real CI parallelism (pytest-xdist running several other CPU-heavy
    # completions concurrently) an 8000-token generation legitimately taking
    # 30-60+ wall-clock seconds would fail this join on timing alone, unrelated to
    # any real regression (observed live: CI failure with the busy thread still
    # alive after 30s while several sibling tests logged 7-14s call times each).
    t.join(timeout=190)
    assert not t.is_alive()
    assert busy.get("status_code") == 200


#
# Multimodal server (mmproj loaded) slot save/restore.
#
# A pure-text slot on a multimodal server and a slot containing images must both support save/restore.
# Erase remains gated on the slot's content.
#

IMG_URL_CAT = "https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/resolve/main/test/91_cat.png"
IMG_URL_TRUCK = "https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/resolve/main/test/11_truck.png"


def _get_img_base64(url: str) -> str:
    response = requests.get(url)
    response.raise_for_status()  # Raise an exception for bad status codes
    return base64.b64encode(response.content).decode("utf-8")


@pytest.fixture
def mmproj_server():
    # tinygemma3 is a small multimodal model: the mmproj is provided by the HF registry API and auto-downloaded on first run.
    os.environ['LLAMA_MEDIA_MARKER'] = '<__media__>'
    mm_server = ServerPreset.tinygemma3()
    mm_server.slot_save_path = "./tmp"
    mm_server.temperature = 0.0
    return mm_server


def test_slot_save_restore_text_only_on_multimodal(mmproj_server):
    server = mmproj_server
    server.start()

    # A pure-text prompt processed on slot 1 of a multimodal server.
    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox jumps over the lazy dog.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    prompt_n = res.body["timings"]["prompt_n"]
    assert prompt_n > 0  # all tokens are processed

    # Saving a pure-text slot must succeed even though an mmproj is loaded.
    res = server.make_request("POST", "/slots/1?action=save", data={
        "filename": "mm_slot1.bin",
    })
    assert res.status_code == 200
    n_saved = res.body["n_saved"]
    assert n_saved > 0  # the slot KV (prompt + generated tokens) was written

    # Restore the saved state into slot 0; it must round-trip exactly.
    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "mm_slot1.bin",
    })
    assert res.status_code == 200
    assert res.body["n_restored"] == n_saved

    # Prefix reuse is not checked with the default SWA cache.
    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox jumps over the lazy dog.",
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200


def test_slot_save_restore_with_image(mmproj_server):
    server = mmproj_server
    # Use the full SWA cache so the restored image prefix can be reused.
    server.swa_full = True
    server.start()

    prompt_cat = {
        "prompt_string": "What is this: <__media__>\n",
        "multimodal_data": [_get_img_base64(IMG_URL_CAT)],
    }
    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 1,
        "cache_prompt": True,
        "prompt": prompt_cat,
    })
    assert res.status_code == 200
    content_cat = res.body["content"]
    prompt_n_full = res.body["timings"]["prompt_n"]
    assert res.body["timings"]["cache_n"] == 0
    assert prompt_n_full > 32  # text plus image tokens are all processed

    res = server.make_request("POST", "/slots/1?action=save", data={
        "filename": "mm_slot_image.bin",
    })
    assert res.status_code == 200
    n_saved = res.body["n_saved"]
    n_written = res.body["n_written"]
    assert n_saved > 0
    assert n_written > 0

    res = server.make_request("POST", "/slots/1?action=erase")
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "mm_slot_image.bin",
    })
    assert res.status_code == 200
    assert res.body["n_restored"] == n_saved
    assert res.body["n_read"] == n_written

    # a different image must not reuse the restored image tokens; only the text prefix before the image is common
    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": {
            "prompt_string": "What is this: <__media__>\n",
            "multimodal_data": [_get_img_base64(IMG_URL_TRUCK)],
        },
    })
    assert res.status_code == 200
    cache_n = res.body["timings"]["cache_n"]
    assert cache_n < 16
    assert res.body["timings"]["prompt_n"] == prompt_n_full - cache_n

    # restore again and resend the same image: the image tokens must be reused and greedy sampling must reproduce the original content
    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "mm_slot_image.bin",
    })
    assert res.status_code == 200
    assert res.body["n_restored"] == n_saved

    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": prompt_cat,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == prompt_n_full - 1
    assert res.body["timings"]["prompt_n"] == 1
    assert res.body["content"] == content_cat


def test_slot_save_restore_with_two_images(mmproj_server):
    server = mmproj_server
    server.swa_full = True
    server.n_ctx = 2048  # two images need more than the default 512 per slot
    server.start()

    prompt = {
        "prompt_string": "A: <__media__> B: <__media__>\n",
        "multimodal_data": [_get_img_base64(IMG_URL_CAT), _get_img_base64(IMG_URL_TRUCK)],
    }
    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 1,
        "cache_prompt": True,
        "prompt": prompt,
    })
    assert res.status_code == 200
    prompt_n_full = res.body["timings"]["prompt_n"]
    assert prompt_n_full > 64

    res = server.make_request("POST", "/slots/1?action=save", data={
        "filename": "mm_slot_two_images.bin",
    })
    assert res.status_code == 200
    n_saved = res.body["n_saved"]

    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "mm_slot_two_images.bin",
    })
    assert res.status_code == 200
    assert res.body["n_restored"] == n_saved

    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": prompt,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == prompt_n_full - 1
    assert res.body["timings"]["prompt_n"] == 1
    content = res.body["content"]

    res = server.make_request("POST", "/slots/1?action=restore", data={
        "filename": "mm_slot_two_images.bin",
    })
    assert res.status_code == 200
    assert res.body["n_restored"] == n_saved

    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": prompt,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == prompt_n_full - 1
    assert res.body["timings"]["prompt_n"] == 1
    content = res.body["content"]

    assert res.body["content"] == content


def test_slot_save_restore_with_image_across_restart(mmproj_server):
    server = mmproj_server
    server.swa_full = True
    server.start()

    prompt_cat = {
        "prompt_string": "What is this: <__media__>\n",
        "multimodal_data": [_get_img_base64(IMG_URL_CAT)],
    }
    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": prompt_cat,
    })
    assert res.status_code == 200
    content = res.body["content"]
    prompt_n_full = res.body["timings"]["prompt_n"]

    res = server.make_request("POST", "/slots/0?action=save", data={
        "filename": "mm_slot_restart.bin",
    })
    assert res.status_code == 200
    n_saved = res.body["n_saved"]

    # restart the server with the same model and mmproj: the saved file must restore in the new process and the image KV must be reused
    server.stop()
    server.start()

    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "mm_slot_restart.bin",
    })
    assert res.status_code == 200
    assert res.body["n_restored"] == n_saved

    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": prompt_cat,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == prompt_n_full - 1
    assert res.body["timings"]["prompt_n"] == 1
    assert res.body["content"] == content


def test_slot_save_restore_image_payload_larger_than_context(mmproj_server):
    server = mmproj_server
    server.swa_full = True
    server.start()

    # the slot context, as the server computed it (n_ctx split across the slots)
    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    n_ctx_slot = res.body["default_generation_settings"]["n_ctx"]

    # a filler token, used to grow the prompt up to the slot context
    res = server.make_request("POST", "/tokenize", data={"content": " hello" * 8})
    assert res.status_code == 200
    assert len(res.body["tokens"]) == 8

    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": {
            "prompt_string": "What is this: <__media__>\n",
            "multimodal_data": [_get_img_base64(IMG_URL_CAT)],
        },
    })
    assert res.status_code == 200

    prompt_cat = {
        "prompt_string": "What is this: <__media__>\n" + " hello" * (n_ctx_slot - res.body["timings"]["prompt_n"] - 8),
        "multimodal_data": [_get_img_base64(IMG_URL_CAT)],
    }
    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": prompt_cat,
    })
    assert res.status_code == 200
    prompt_n_full = res.body["timings"]["cache_n"] + res.body["timings"]["prompt_n"]

    res = server.make_request("POST", "/slots/0?action=save", data={
        "filename": "mm_slot_large_payload.bin",
    })
    assert res.status_code == 200

    path = os.path.join(server.slot_save_path, "mm_slot_large_payload.bin")
    with open(path, "rb") as f:
        data = bytearray(f.read())
    payload_size = struct.unpack_from("=I", data, STATE_FILE_HEADER_SIZE - 4)[0]
    assert payload_size > n_ctx_slot  # the scenario under test: the payload does not fit in n_ctx

    # drop the image from the slot, then restore it from the file
    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox",
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "mm_slot_large_payload.bin",
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": prompt_cat,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == prompt_n_full - 1
    assert res.body["timings"]["prompt_n"] == 1


def test_slot_restore_media_file_without_mmproj(mmproj_server):
    server = mmproj_server
    server.start()

    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": {
            "prompt_string": "What is this: <__media__>\n",
            "multimodal_data": [_get_img_base64(IMG_URL_CAT)],
        },
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/0?action=save", data={
        "filename": "mm_slot_no_mmproj.bin",
    })
    assert res.status_code == 200

    # restart the same model without the mmproj: restoring the media file must fail gracefully and leave the slot usable
    server.stop()
    server.no_mmproj = True
    server.start()

    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "mm_slot_no_mmproj.bin",
    })
    assert res.status_code == 400
    assert "Cannot restore media tokens without an mmproj" in res.body["error"]["message"]

    # A failed restore must leave the slot empty and usable.
    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 1,
        "cache_prompt": True,
        "prompt": "The quick brown fox",
    })
    assert res.status_code == 200
    content = res.body["content"]

    res = server.make_request("POST", "/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "id_slot": 0,
        "cache_prompt": True,
        "prompt": "The quick brown fox",
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] == 0
    assert res.body["content"] == content


def test_request_pinned_to_busy_slot_does_not_touch_its_context():
    # a request pinned to a slot that is still generating is deferred. Before it is,
    # slot selection must not run the prompt cache update on that slot: it would load
    # another prompt's cached state into the running task mid-generation
    global server
    server.n_slots = 2
    server.n_ctx = 2048
    server.server_slots = True
    server.start()

    prompt_a = "Once upon a time there was a little girl named Lily who loved to play in the park"
    prompt_b = "The old man walked slowly to the harbor to watch the ships"
    data_a = {"prompt": prompt_a, "id_slot": 1, "n_predict": 1800, "ignore_eos": True, "cache_prompt": True}

    # put prompt_b in the prompt cache: run it on slot 1, then displace it
    for p in [prompt_b, "Tom had a red ball"]:
        res = server.make_request("POST", "/completion", data={"prompt": p, "id_slot": 1, "n_predict": 4})
        assert res.status_code == 200

    solo = server.make_request("POST", "/completion", data={**data_a, "id_slot": 0})
    assert solo.status_code == 200

    out = {}
    thread = threading.Thread(target=lambda: out.__setitem__("a", server.make_request("POST", "/completion", data=data_a)))
    thread.start()
    busy = False
    for _ in range(2000):
        slots = server.make_request("GET", "/slots").body
        if slots[1]["is_processing"]:
            busy = True
            break
    assert busy
    res = server.make_request("POST", "/completion", data={"prompt": prompt_b, "id_slot": 1, "n_predict": 4})
    assert res.status_code == 200
    thread.join()

    assert out["a"].status_code == 200
    assert out["a"].body["content"] == solo.body["content"]


@pytest.mark.parametrize("action", ["save", "restore", "erase"])
@pytest.mark.parametrize("id_slot", [99, -1])
def test_slot_action_nonexistent_slot_is_rejected(action, id_slot, tmp_path):
    global server
    server.start()
    res = server.make_request("POST", f"/slots/{id_slot}?action={action}", data={"filename": "nope.bin"})
    assert res.status_code == 400
    assert "Invalid slot ID" in res.body["error"]["message"]
    assert not (tmp_path / "nope.bin").exists()


@pytest.fixture
def swa_server():
    swa = ServerPreset.tinygemma3()
    swa.slot_save_path = "./tmp"
    swa.temperature = 0.0
    swa.cache_ram = 0
    # Keep the first prompt checkpoint before the divergence point.
    swa.n_ubatch = 32
    return swa


# the non-ASCII name checks that the appendix lands in the same file as the llama state on Windows
@pytest.mark.parametrize("filename", ["ckpt_slot1.bin", "ckpt_slot1_é.bin"])
def test_slot_restore_preserves_context_checkpoints(swa_server, filename):
    server = swa_server
    server.start()

    base = "The quick brown fox jumps over the lazy dog. " * 20

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "The first ending of this story is a happy one.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    n_full = res.body["timings"]["prompt_n"]

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "But the second ending was different and sad.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    n_live = res.body["timings"]["prompt_n"]
    assert n_live < n_full

    res = server.make_request("POST", "/slots/1?action=erase")
    assert res.status_code == 200

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "The first ending of this story is a happy one.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/1?action=save", data={
        "filename": filename,
    })
    assert res.status_code == 200
    assert res.body["n_saved"] > 0
    ckpt_file = os.path.join(server.slot_save_path, filename)
    assert res.body["n_written"] == os.path.getsize(ckpt_file)

    res = server.make_request("POST", "/completion", data={
        "prompt": "Unrelated text with no common prefix occupies the slot now.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/1?action=restore", data={
        "filename": filename,
    })
    assert res.status_code == 200
    assert res.body["n_read"] == os.path.getsize(ckpt_file)

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "But the second ending was different and sad.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["prompt_n"] == n_live


# checkpoint appendix: magic(4) version(4) count(4), then per checkpoint
# n_tokens(8) pos_min(4) pos_max(4) and three blobs (target, draft, speculative), each size(8) + data
def parse_ckpt_appendix(data):
    off = data.find(struct.pack("<II", 0x504b4353, 1))
    assert off > 0
    count = struct.unpack_from("<I", data, off + 8)[0]
    ckpts = []
    pos = off + 12
    for _ in range(count):
        start = pos
        pos += 16
        blobs = []
        for _ in range(3):
            n = struct.unpack_from("<Q", data, pos)[0]
            blobs.append(pos + 8)
            pos += 8 + n
        ckpts.append((start, pos, blobs[0]))
    assert pos == len(data)
    return off, ckpts


# a damaged appendix must be ignored, or its checkpoints dropped when they fail to load, without aborting the server
@pytest.mark.parametrize("damage", ["oversized_blob", "empty_target", "corrupt_state", "many_checkpoints"])
def test_slot_restore_damaged_checkpoint_appendix(swa_server, damage):
    server = swa_server
    server.start()

    base = "The quick brown fox jumps over the lazy dog. " * 20

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "The first ending of this story is a happy one.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "But the second ending was different and sad.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    n_live = res.body["timings"]["prompt_n"]

    res = server.make_request("POST", "/slots/1?action=erase")
    assert res.status_code == 200

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "The first ending of this story is a happy one.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/1?action=save", data={
        "filename": "ckpt_damaged.bin",
    })
    assert res.status_code == 200

    path = os.path.join(server.slot_save_path, "ckpt_damaged.bin")
    with open(path, "rb") as f:
        data = bytearray(f.read())
    off, ckpts = parse_ckpt_appendix(data)

    if damage == "oversized_blob":
        # the first target blob declares a size that cannot be allocated, it must be rejected before allocating
        data = data[:ckpts[0][0] + 16] + struct.pack("<Q", 1 << 62)
    elif damage == "empty_target":
        # the target blobs are removed and their size set to 0, a valid save never writes an empty target state
        for start, end, tgt in reversed(ckpts):
            size = struct.unpack_from("<Q", data, tgt - 8)[0]
            data = data[:tgt - 8] + struct.pack("<Q", 0) + data[tgt + size:]
    elif damage == "corrupt_state":
        # the sizes are intact, but the target states do not load
        for _, _, tgt in ckpts:
            struct.pack_into("<I", data, tgt, 0xdeadbeef)
    else:
        # more than 1024 entries: one-byte fillers that never match go first, the real checkpoints stay last
        filler = struct.pack("<qiiQBQQ", 0, 0, 1 << 30, 1, 0, 0, 0)
        data = data[:off + 12] + filler * (1025 - len(ckpts)) + data[off + 12:]
        struct.pack_into("<I", data, off + 8, 1025)

    with open(path, "wb") as f:
        f.write(data)

    res = server.make_request("POST", "/slots/1?action=restore", data={
        "filename": "ckpt_damaged.bin",
    })
    assert res.status_code == 200
    if damage in ("oversized_blob", "empty_target"):
        assert res.body["n_read"] == off

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "But the second ending was different and sad.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    if damage == "many_checkpoints":
        assert res.body["timings"]["prompt_n"] == n_live
    else:
        assert res.body["timings"]["prompt_n"] > n_live


# the draft blobs of the checkpoint appendix are not covered by the main payload checks,
# so restoring into a server with another draft KV cache type must not abort
@pytest.mark.parametrize("ctkd_restore", ["f16", "q8_0"])
def test_slot_restore_checkpoints_draft_kv_type_change(swa_server, ctkd_restore):
    server = swa_server
    server.model_draft_hf_repo = "ggml-org-dev/tinygemma3-GGUF:Q8_0"  # same file as the target, already in the HF cache
    server.spec_type = "draft-simple"
    server.ctkd = "f16"
    server.start()

    base = "The quick brown fox jumps over the lazy dog. " * 20

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "The first ending of this story is a happy one.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "But the second ending was different and sad.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    n_live = res.body["timings"]["prompt_n"]

    res = server.make_request("POST", "/slots/1?action=erase")
    assert res.status_code == 200

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "The first ending of this story is a happy one.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/slots/1?action=save", data={
        "filename": "ckpt_draft_slot1.bin",
    })
    assert res.status_code == 200

    server.stop()
    server.ctkd = ctkd_restore
    server.start()

    res = server.make_request("POST", "/slots/1?action=restore", data={
        "filename": "ckpt_draft_slot1.bin",
    })
    assert res.status_code == 200

    res = server.make_request("POST", "/completion", data={
        "prompt": base + "But the second ending was different and sad.",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["prompt_n"] == n_live


# a SWA window smaller than the prompt, so a saved state holds only the cells inside the window
@pytest.fixture
def swa_window_server(tmp_path):
    swa = ServerPreset.tinygemma3()
    swa.override_kv = "gemma3.attention.sliding_window=int:64"
    swa.slot_save_path = str(tmp_path)
    swa.temperature = 0.0
    swa.n_predict = 8
    return swa


SWA_PROMPT = "The quick brown fox jumps over the lazy dog. " * 30


def tokenize(server, text):
    res = server.make_request("POST", "/tokenize", data={"content": text})
    assert res.status_code == 200
    return res.body["tokens"]


# the first turn and the exact token continuation of it, so the next turn extends the saved state
def swa_turns(server, id_slot):
    res = server.make_request("POST", "/completion", data={
        "prompt": tokenize(server, SWA_PROMPT),
        "id_slot": id_slot,
        "cache_prompt": True,
        "return_tokens": True,
    })
    assert res.status_code == 200
    return tokenize(server, SWA_PROMPT) + res.body["tokens"] + tokenize(server, " The end.")


def swa_next(server, id_slot, prompt):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": id_slot,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    return res.body["timings"]


# a restored SWA state holds the window the next token needs, so it is reused as is
def test_slot_restore_swa_window(swa_window_server):
    server = swa_window_server
    server.cache_ram = 0
    server.start()

    prompt = {id_slot: swa_turns(server, id_slot) for id_slot in [0, 1]}
    assert prompt[0] == prompt[1]

    res = server.make_request("POST", "/slots/0?action=save", data={"filename": "swa_slot0.bin"})
    assert res.status_code == 200
    res = server.make_request("POST", "/slots/0?action=erase")
    assert res.status_code == 200
    res = server.make_request("POST", "/slots/0?action=restore", data={"filename": "swa_slot0.bin"})
    assert res.status_code == 200

    timings = {id_slot: swa_next(server, id_slot, prompt[id_slot]) for id_slot in [0, 1]}

    assert timings[0]["cache_n"]  == timings[1]["cache_n"]
    assert timings[0]["prompt_n"] == timings[1]["prompt_n"]


# a SWA state loaded back from the RAM prompt cache is reused as is
def test_prompt_cache_swa_window(swa_window_server):
    server = swa_window_server
    server.n_slots = 1

    def run(other_prompt_first):
        server.start()
        prompt = swa_turns(server, 0)
        if other_prompt_first:
            res = server.make_request("POST", "/completion", data={"prompt": "Once upon a time " * 60, "cache_prompt": True})
            assert res.status_code == 200
        timings = swa_next(server, 0, prompt)
        server.stop()
        return timings

    direct = run(False)
    cached = run(True)

    assert cached["cache_n"]  == direct["cache_n"]
    assert cached["prompt_n"] == direct["prompt_n"]


# the RAM prompt cache spills an evicted entry to the slot dir, and a later miss restores it from there
# instead of re-processing the whole prompt. tinygemma3 with a small SWA window stands in for the fleet's
# hybrid/recurrent models: it cannot reuse a partial memory either, so a miss is a full re-prefill
PROMPT_CACHE_DISK_MIN_TOKENS = 4096  # server-context.cpp


def disk_cache_server(slot_save_path, cache_ram=20):
    srv = ServerPreset.tinygemma3()
    srv.override_kv = "gemma3.attention.sliding_window=int:64"
    srv.slot_save_path = slot_save_path
    srv.temperature = 0.0
    srv.n_predict = 4
    srv.n_slots = 1
    srv.n_ctx = 8192
    # an entry for long_prompt() is ~13 MiB: 20 MiB holds one, so the next one evicts it;
    # 1 MiB holds none, so the RAM cache skips every entry as too large
    srv.cache_ram = cache_ram
    return srv


def long_prompt(i):
    return f"Story {i}. " + f"The quick brown fox number {i} jumps over the lazy dog. " * 400


def timed_completion(srv, prompt):
    t0 = time.perf_counter()
    res = srv.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True})
    assert res.status_code == 200
    return res.body["timings"], time.perf_counter() - t0


def spill_files(path):
    return sorted(f for f in os.listdir(path) if f.startswith("prompt-cache-") and f.endswith(".bin"))


# cache_ram=-1: no size limit, so only the token limit (n_ctx) evicts
@pytest.mark.parametrize("with_disk,cache_ram,draft", [(True, 20, False), (True, 1, False), (True, -1, False), (True, 40, True), (False, 20, False)])
def test_prompt_cache_disk_restores_evicted_prompt(tmp_path, with_disk, cache_ram, draft):
    srv = disk_cache_server(str(tmp_path) if with_disk else None, cache_ram)
    if draft:
        # the entry then also holds the draft context, written as the draft appendix
        srv.model_draft_hf_repo = srv.model_hf_repo
        srv.spec_type = "draft-simple"
    srv.start()

    cold, cold_s = timed_completion(srv, long_prompt(0))
    assert cold["prompt_n"] >= PROMPT_CACHE_DISK_MIN_TOKENS
    # other prompts, so the RAM cache evicts the first one
    for i in range(1, 4):
        timed_completion(srv, long_prompt(i))

    again, again_s = timed_completion(srv, long_prompt(0))
    print(f"with_disk={with_disk} cache_ram={cache_ram}: cold prompt_n={cold['prompt_n']} prompt_ms={cold['prompt_ms']:.1f} wall={cold_s:.3f}s; "
          f"again prompt_n={again['prompt_n']} cache_n={again['cache_n']} prompt_ms={again['prompt_ms']:.1f} wall={again_s:.3f}s")

    if not with_disk:
        # evicted and gone: the whole prompt is processed again
        assert again["prompt_n"] >= cold["prompt_n"] - 64
        return

    # restored from disk: only the tail of the prompt is processed
    assert again["cache_n"] >= cold["prompt_n"] - 64
    assert again["prompt_n"] <= 64
    assert again["prompt_ms"] < cold["prompt_ms"] / 4

    # the spilled files are ordinary slot save files: the explicit restore endpoint reads them too
    files = spill_files(tmp_path)
    assert len(files) >= 3
    for f in files:
        res = srv.make_request("POST", "/slots/0?action=restore", data={"filename": f})
        assert res.status_code == 200
        assert res.body["n_read"] == os.path.getsize(tmp_path / f)


# a short prompt is not worth a disk round trip
def test_prompt_cache_disk_skips_short_prompts(tmp_path):
    srv = disk_cache_server(str(tmp_path))
    srv.start()
    for i in range(6):
        res = srv.make_request("POST", "/completion", data={"prompt": f"Story {i}. " + "Once upon a time " * 20, "cache_prompt": True})
        assert res.status_code == 200
    assert spill_files(tmp_path) == []


# a disk file that fails to restore must not cost the request what the RAM cache would have given it
def test_prompt_cache_disk_failed_restore_keeps_ram_hit(tmp_path):
    srv = disk_cache_server(str(tmp_path))
    srv.n_ctx = 16384
    srv.start()

    short = long_prompt(0)
    full  = short + "Chapter two. " + "A slow green turtle number 7 walks under the busy bridge. " * 400

    # a slot file for the full prompt, with its token list intact and its state cut short
    res = timed_completion(srv, full)[0]
    assert res["prompt_n"] - len(srv.make_request("POST", "/tokenize", data={"content": short}).body["tokens"]) > PROMPT_CACHE_DISK_MIN_TOKENS + 64
    res = srv.make_request("POST", "/slots/0?action=save", data={"filename": "broken.bin"})
    assert res.status_code == 200
    broken = tmp_path / "broken.bin"
    size = os.path.getsize(broken)
    with open(broken, "r+b") as f:
        f.truncate(size // 2)

    # the RAM cache then holds the short prompt (a ~13 MiB entry; the full one does not fit in 20 MiB)
    short_res = timed_completion(srv, short)[0]
    timed_completion(srv, "Once upon a time " * 20)

    # the broken file beats the RAM entry by more than PROMPT_CACHE_DISK_MIN_TOKENS, so it is tried first and fails;
    # the request must still reuse the RAM entry, not start from an empty slot
    again = timed_completion(srv, full)[0]
    print(f"short prompt_n={short_res['prompt_n']} cache_n={short_res['cache_n']}; again prompt_n={again['prompt_n']} cache_n={again['cache_n']}")
    assert again["cache_n"] >= short_res["prompt_n"] + short_res["cache_n"] - 64

    # a later request does not try the broken file again
    again2 = timed_completion(srv, full)[0]
    assert again2["cache_n"] >= again["prompt_n"] + again["cache_n"] - 64


# a spill never overwrites a file that holds another prompt under the name it would use
def test_prompt_cache_disk_name_taken_by_other_prompt(tmp_path):
    srv = disk_cache_server(str(tmp_path))
    srv.start()
    for i in range(4):
        timed_completion(srv, long_prompt(i))
    # prompts 0 and 1 were evicted and spilled, in that order
    files = sorted(spill_files(tmp_path), key=lambda f: os.path.getmtime(tmp_path / f))
    assert len(files) == 2
    name_0, name_1 = files
    # the name of prompt 0 now holds prompt 1
    shutil.copyfile(tmp_path / name_1, tmp_path / name_0)
    with open(tmp_path / name_0, "rb") as f:
        taken = f.read()

    # prompt 0 is not on disk any more: it is processed again, then evicted and spilled again
    for i in [0, 4, 5]:
        timed_completion(srv, long_prompt(i))

    with open(tmp_path / name_0, "rb") as f:
        assert f.read() == taken
    assert name_0.removesuffix(".bin") + "-1.bin" in spill_files(tmp_path)


# SIGTERM must flush the RAM-only prompt cache to disk, not just an entry the cache already evicted: with no size
# limit the RAM cache never evicts, so without the flush a restart would lose this prompt entirely
def test_prompt_cache_disk_flushes_on_sigterm(tmp_path):
    srv = disk_cache_server(str(tmp_path), cache_ram=-1)
    srv.start()

    cold = timed_completion(srv, long_prompt(0))[0]
    assert cold["prompt_n"] >= PROMPT_CACHE_DISK_MIN_TOKENS
    assert spill_files(tmp_path) == []  # still only in RAM, not evicted

    srv.stop()
    files = spill_files(tmp_path)
    assert len(files) == 1

    srv.start()
    again = timed_completion(srv, long_prompt(0))[0]
    assert again["cache_n"] >= cold["prompt_n"] - 64
    assert again["prompt_n"] <= 64
