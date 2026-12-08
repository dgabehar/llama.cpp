// --literal-input-tokens outside the chat endpoints: tokenizing parts of a text, templated rerank and speech

#include "testing.h"

#include "../tools/server/server-common.h"

#include "chat.h"
#include "chat-tts-norm.h"
#include "common.h"
#include "gguf.h"
#include "llama.h"

#include <filesystem>
#include <fstream>
#include <memory>

using model_ptr = std::unique_ptr<llama_model, decltype(&llama_model_free)>;

static model_ptr load_vocab(const std::string & path, const char * metaspace_prepend_scheme = nullptr) {
    llama_model_kv_override overrides[2] = {};
    if (metaspace_prepend_scheme) {
        std::snprintf(overrides[0].key, sizeof(overrides[0].key), "%s", "tokenizer.ggml.metaspace.prepend_scheme");
        overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        std::snprintf(overrides[0].val_str, sizeof(overrides[0].val_str), "%s", metaspace_prepend_scheme);
    }
    llama_model_params params = llama_model_default_params();
    params.vocab_only         = true;
    params.kv_overrides       = overrides;
    model_ptr model(llama_model_load_from_file(path.c_str(), params), llama_model_free);
    if (!model) {
        throw std::runtime_error("failed to load " + path);
    }
    return model;
}

static std::string pieces(const llama_vocab * vocab, const llama_tokens & tokens) {
    std::string out;
    for (const auto id : tokens) {
        out += common_token_to_piece(vocab, id, true);
    }
    return out;
}

static llama_tokens tokenize_part(const llama_vocab * vocab, const std::string & text, bool after_special) {
    llama_tokens tokens(text.size() + 8);
    const int n = llama_tokenize_part(vocab, text.data(), text.size(), tokens.data(), tokens.size(), true, after_special);
    GGML_ASSERT(n >= 0);
    tokens.resize(n);
    return tokens;
}

static long count_control(const llama_vocab * vocab, const llama_tokens & tokens) {
    return std::count_if(tokens.begin(), tokens.end(), [&](llama_token id) { return llama_vocab_get_attr(vocab, id) & LLAMA_TOKEN_ATTR_CONTROL; });
}

static void test_tokenize_part(testing & t) {
    t.test("SPM: a space prefix only after a special token", [](testing & t) {
        const auto model = load_vocab("models/ggml-vocab-llama-spm.gguf");
        const llama_vocab * vocab = llama_model_get_vocab(model.get());
        const llama_tokens full = common_tokenize(vocab, "</s>Hello", false, true);
        t.assert_equal("no prefix", std::string("Hello"), pieces(vocab, tokenize_part(vocab, "Hello", false)));
        t.assert_equal("prefix after a special token", std::string(" Hello"), pieces(vocab, tokenize_part(vocab, "Hello", true)));
        t.assert_true("as in the whole text", llama_tokens(full.begin() + 1, full.end()) == tokenize_part(vocab, "Hello", true));
        t.assert_true("a special token inside the part", full == tokenize_part(vocab, "</s>Hello", false));
        t.assert_true("segments", full == common_chat_tokenize_segments(vocab, { { "</s>", false }, { "Hello", true } }, false));
    });

    t.test("SPM, metaspace first: a part never has a space prefix", [](testing & t) {
        const auto model = load_vocab("models/ggml-vocab-llama-spm.gguf", "first");
        const llama_vocab * vocab = llama_model_get_vocab(model.get());
        const llama_tokens full = common_tokenize(vocab, "</s>Hello", false, true);
        t.assert_equal("the whole text has one", std::string(" Hello"), pieces(vocab, common_tokenize(vocab, "Hello", false, true)));
        t.assert_equal("the part has none", std::string("Hello"), pieces(vocab, tokenize_part(vocab, "Hello", false)));
        t.assert_true("after a special token, as in the whole text", llama_tokens(full.begin() + 1, full.end()) == tokenize_part(vocab, "Hello", true));
        t.assert_true("segments", full == common_chat_tokenize_segments(vocab, { { "</s>", false }, { "Hello", true } }, false));
    });

    t.test("BPE, metaspace first: a part never has the metaspace", [](testing & t) {
        const auto model = load_vocab("models/ggml-vocab-qwen35.gguf", "first");
        const llama_vocab * vocab = llama_model_get_vocab(model.get());
        t.assert_true("the whole text has one", common_tokenize(vocab, "Hello", false, true) != tokenize_part(vocab, "Hello", false));
        for (const bool after_special : { false, true }) {
            t.assert_equal("the part has none", std::string("Hello"), pieces(vocab, tokenize_part(vocab, "Hello", after_special)));
        }
    });
}

// the vocab with task templates and tts dictionaries added to its metadata
static model_ptr load_with_templates(const std::vector<std::pair<std::string, std::string>> & templates,
                                     const common_tts_dicts & dicts = {}) {
    const std::string path = (std::filesystem::temp_directory_path() / "test-literal-input.gguf").string();
    gguf_init_params params = { /* .no_alloc = */ true, /* .ctx = */ nullptr };
    gguf_context * gguf = gguf_init_from_file("models/ggml-vocab-llama-spm.gguf", params);
    GGML_ASSERT(gguf != nullptr);
    for (const auto & [name, source] : templates) {
        gguf_set_val_str(gguf, ("tokenizer.chat_template." + name).c_str(), source.c_str());
    }
    const auto set_strings = [&](const std::string & key, const std::vector<std::string> & strings) {
        std::vector<const char *> data = { "" }; // never a null pointer
        for (const auto & str : strings) {
            data.push_back(str.c_str());
        }
        gguf_set_arr_str(gguf, key.c_str(), data.data() + 1, strings.size());
    };
    std::vector<std::string> names;
    for (const auto & [name, dict] : dicts) {
        names.push_back(name);
        set_strings("tokenizer.tts_dict." + name + ".keys",   dict.keys);
        set_strings("tokenizer.tts_dict." + name + ".values", dict.values);
    }
    if (!names.empty()) {
        set_strings("tokenizer.tts_dicts", names);
    }
    const bool written = gguf_write_to_file(gguf, path.c_str(), /* only_meta = */ true);
    gguf_free(gguf);
    GGML_ASSERT(written);
    auto model = load_vocab(path);
    std::filesystem::remove(path);
    return model;
}

static void test_rerank(testing & t) {
    t.test("templated rerank", [](testing & t) {
        const auto model = load_with_templates({ { "rerank", "<s>{query}</s><s>{document}</s>" } });
        const llama_vocab * vocab = llama_model_get_vocab(model.get());
        const auto tokens = [&](const std::string & query, const std::string & doc, bool literal) {
            return format_prompt_rerank(model.get(), vocab, nullptr, query, doc, {}, {}, mtmd_helper_init_opt_default(), literal).get_tokens();
        };
        t.assert_true("no special token in the input: no change", tokens("a", "b", false) == tokens("a", "b", true));
        t.assert_equal("parsed without the flag", 6L, count_control(vocab, tokens("a</s>", "<s>b", false)));
        t.assert_equal("only those of the template with it", 4L, count_control(vocab, tokens("a</s>", "<s>b", true)));
        // as text, the start tag in the document has the space prefix of this vocab after the template's tag
        t.assert_equal("the text", std::string("<s> a</s></s><s> <s>b</s>"), pieces(vocab, tokens("a</s>", "<s>b", true)));
    });
}

static void test_speech(testing & t) {
    // each template can make a special token that is not in the input as such
    const std::vector<std::pair<const char *, const char *>> cases = {
        { "input as it is",      "<s>{{ messages[0].content | replace('#', '') }}</s>" },
        { "tts_norm_sub",        "<s>{{ tts_norm_sub(messages[0].content, '#', '') }}</s>" },
        { "tts_norm_sub, mixed", "<s>{{ tts_norm_sub('<' ~ (messages[0].content | replace('<', '')), '#', '') }}</s>" },
        { "tts_norm_scan",       "<s>{% for s in tts_norm_scan(messages[0].content ~ '.', [['x', '#']]) %}{% if not s.rule %}{{ s.text }}{% endif %}{% endfor %}</s>" },
    };
    for (const auto & [name, source] : cases) {
        t.test(name, [source = std::string(source)](testing & t) {
            const auto model = load_with_templates({ { "tts", source } });
            const llama_vocab * vocab = llama_model_get_vocab(model.get());
            const auto tmpls = common_chat_templates_init(model.get(), "");
            common_chat_prompt parts;
            const std::string prompt = common_chat_get_tts_prompt(tmpls.get(), "</#s>", "", "", nullptr, &parts);
            t.assert_equal("the same text with the parts", prompt, common_chat_get_tts_prompt(tmpls.get(), "</#s>"));
            t.assert_equal("parts", prompt, parts.str());
            t.assert_true("the special token is input", !common_chat_literal_segments(vocab, parts).empty());
            parts = {};
            common_chat_get_tts_prompt(tmpls.get(), "hello", "", "", nullptr, &parts);
            t.assert_true("those of the template are not", common_chat_literal_segments(vocab, parts).empty());
        });
    }
}

// the "tts" templates of the repo with plain input: their own control tags must not become input
static void test_speech_templates(testing & t) {
    struct tts_case {
        const char * file;
        std::string input;
        std::vector<const char *> tags; // added by the template
        common_tts_dicts dicts;
    };
    const std::string plain = "Hello world, it costs $5.50 at 3:30pm (5km). Mr. Smith has 2 mp3 files from the 1990s!";

    // the dictionaries are empty, but for what the templates cannot do without
    common_tts_dicts voca;
    for (const char * name : { "abbreviations", "accents", "align", "chat", "endings", "exact_units", "exceptions", "functions",
            "homograph_plurals", "homograph_rules", "homograph_shared", "homographs", "letters", "lexicon", "name_starts",
            "names", "nfkc", "patterns", "phrases", "units" }) {
        voca[name] = {};
    }
    for (char c = 'a'; c <= 'z'; c++) {
        voca["letters"].keys.emplace_back(1, c);
        voca["letters"].values.emplace_back("\"AH0\"");
    }
    voca["patterns"] = { { "units" }, { "\"km\"" } };
    common_tts_dicts kokoro;
    for (const char * name : { "gold", "gold_gb", "silver", "silver_gb", "lts", "lts_gb", "pos_tagdict", "pos_weights" }) {
        kokoro[name] = {};
    }
    kokoro["pos_classes"] = { { "" }, { "[\"NN\"]" } };

    const std::vector<tts_case> cases = {
        { "MiniMaxAI-MiniMax-Music3-tts", "[Tags]\n# Title\n- **bpm** is 92.\n[Lyrics]\n[Verse] hello world ^ again",
          { "<|im_start|>", "<|caption_start|>", "<|im_end|>", "<|audio_start|>" }, {} },
        { "n4ze3m-tiny-voca-tts",   plain, { "<sp>", "<eos>" }, voca },
        { "hexgrad-Kokoro-82M-tts", plain, {}, kokoro },
        { "Zyphra-ZONOS3-Mini-tts", plain, {}, {} },
    };
    // stands for the unknown word model, CMUdict notation
    const auto g2p = [](const std::string &) { return std::string("HH AH0 L OW1"); };
    for (const auto & c : cases) {
        t.test(c.file, [&](testing & t) {
            std::ifstream file(std::string("models/templates/") + c.file + ".jinja", std::ios::binary);
            const std::string source((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            GGML_ASSERT(!source.empty());
            const auto model = load_with_templates({ { "tts", source } }, c.dicts);
            const auto tmpls = common_chat_templates_init(model.get(), "");
            common_chat_prompt parts;
            const std::string prompt = common_chat_get_tts_prompt(tmpls.get(), c.input, "", "", g2p, &parts);
            t.assert_equal("parts", prompt, parts.str());
            std::string input;
            for (const auto & part : parts.parts) {
                input += part.is_input() ? part.text : "";
            }
            t.assert_true("some of the output is input", !input.empty());
            if (!t.assert_true("no tag is input", input.find('<') == std::string::npos)) {
                t.log("input: " + input);
            }
            for (const char * tag : c.tags) {
                if (!t.assert_true(tag, prompt.find(tag) != std::string::npos)) {
                    t.log("prompt: " + prompt);
                }
            }
        });
    }
}

int main() {
    llama_backend_init();
    testing t;
    t.test("tokenize part", test_tokenize_part);
    t.test("rerank", test_rerank);
    t.test("speech", test_speech);
    t.test("speech templates of the repo", test_speech_templates);
    return t.summary();
}
