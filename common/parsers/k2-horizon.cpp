#include "parsers.h"
#include "log.h"

#include <atomic>
#include <optional>

// K2 Horizon format (upstream's, plus the fleet's tolerance for the official weights' quirks, see FLEET.md):
// - Reasoning: <ifm|think>...</ifm|think>, or <ifm|think_fast>/<ifm|think_faster> for medium/low reasoning_effort
// - Tool calls: <ifm|tool_calls><ifm|tool_call>...</ifm|tool_call>...</ifm|tool_calls>, one call per <ifm|tool_call>:
//   xml (default): name <ifm|arg_key>k</ifm|arg_key> [<ifm|arg_type>t</ifm|arg_type>] <ifm|arg_value>v</ifm|arg_value> ...
//   json:          {"name": "...", "arguments": {...}}
common_chat_params common_chat_params_init_k2_horizon(const common_chat_template &          tmpl,
                                                      const autoparser::generation_params & inputs) {
    common_chat_params data;

    // The template requires a thinking field on every assistant message
    auto messages = inputs.messages;
    for (auto & msg : messages) {
        if (msg.value("role", "") == "assistant" && !msg.contains("reasoning_content")) {
            msg["reasoning_content"] = "";
        }
    }

    data.prompt            = common_chat_template_direct_apply_impl(tmpl, inputs, messages);
    data.generation_prompt = common_chat_template_generation_prompt_impl(tmpl, inputs, messages);
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking = true;

    const std::string effort      = inputs.extra_context.value("reasoning_effort", "high");
    const std::string call_format = inputs.extra_context.value("tool_call_format", "xml");

    // Templates that handle enable_thinking disable it with an empty <ifm|think></ifm|think> block for every effort
    const bool thinking_off = !inputs.enable_thinking && tmpl.source().find("enable_thinking") != std::string::npos;
    const std::string think = thinking_off       ? "ifm|think"        :
                              effort == "medium" ? "ifm|think_fast"   :
                              effort == "low"    ? "ifm|think_faster" : "ifm|think";

    const std::string GEN_PREFIX    = "<|ifm|im_start|>assistant\n";
    const std::string THINK_START   = "<" + think + ">";
    const std::string THINK_END     = "</" + think + ">";
    const std::string SECTION_START = "<ifm|tool_calls>";
    const std::string SECTION_END   = "</ifm|tool_calls>";
    const std::string CALL_START    = "<ifm|tool_call>";
    const std::string CALL_END      = "</ifm|tool_call>";
    const std::string ARG_KEY       = "<ifm|arg_key>";
    const std::string ARG_KEY_END   = "</ifm|arg_key>";
    const std::string ARG_TYPE      = "<ifm|arg_type>";
    const std::string ARG_TYPE_END  = "</ifm|arg_type>";
    const std::string ARG_VAL       = "<ifm|arg_value>";
    const std::string ARG_VAL_END   = "</ifm|arg_value>";

    // The official weights do not stick to the template's shape (FLEET.md "K2-Horizon"): any effort's open tag
    // may be emitted, any effort's close tag may end the reasoning, a call may follow without a close tag, ...
    // Every effort's tag family is therefore accepted; the request's own tag only comes first.
    std::vector<std::string> think_names = { think };
    for (const char * n : { "ifm|think", "ifm|think_fast", "ifm|think_faster" }) {
        if (think != n) {
            think_names.push_back(n);
        }
    }
    std::vector<std::string> open_tags;
    std::vector<std::string> close_tags;
    for (const auto & n : think_names) {
        open_tags.push_back("<" + n + ">");
        close_tags.push_back("</" + n + ">");
    }

    // what may follow the answer before the model derails: a second close tag, harmony/Kimi delimiters, EOG text
    std::vector<std::string> stray_ends = close_tags;
    stray_ends.insert(stray_ends.end(), { "<|close|>", "<|sep|>", "<|open|>", "<|ifm|im_end|>", "<|ifm|endoftext|>" });
    // tool-call markup of a request that cannot take a call (no tools, tool_choice none): dropped from the content
    const std::vector<std::string> stray_ends_no_tools = {
        ARG_VAL_END, CALL_END, SECTION_END, SECTION_START, CALL_START, ARG_KEY, ARG_VAL,
        "<|tool_calls_section_begin|>", "<|tool_call_begin|>",
    };
    // Kimi-form call (`<|tool_call_begin|>name<|sep|>{json}<|tool_call_end|>`), also emitted by the model
    const std::vector<std::string> kimi_openers = { "<|tool_calls_section_begin|>", "<|tool_call_begin|>" };

    // the model also writes Kimi-form calls: cut them too under tool_choice none
    data.extra_call_openers = kimi_openers;

    data.thinking_start_tag = THINK_START;
    data.thinking_end_tags  = close_tags;

    data.preserved_tokens = close_tags;
    data.preserved_tokens.insert(data.preserved_tokens.end(), open_tags.begin(), open_tags.end());
    data.preserved_tokens.insert(data.preserved_tokens.end(), {
        SECTION_START, SECTION_END, CALL_START, CALL_END,
        ARG_KEY, ARG_KEY_END, ARG_TYPE, ARG_TYPE_END, ARG_VAL, ARG_VAL_END,
    });

    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, "<|ifm|im_start|>assistant" },
        { COMMON_CHAT_ROLE_USER,      "<|ifm|im_start|>user"      },
        { COMMON_CHAT_ROLE_TOOL,      "<|ifm|im_start|>tool"      },
        { COMMON_CHAT_ROLE_SYSTEM,    "<|ifm|im_start|>system"    },
    };

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = inputs.json_schema.is_object() && !inputs.json_schema.empty();
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    auto uses_tools          = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
    auto include_grammar     = has_response_format || uses_tools;
    auto required            = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;
    // the lenient shapes (below) apply when the reasoning is extracted; reasoning_format none keeps the raw text
    const bool lenient       = extract_reasoning;

    if (extract_reasoning) {
        // the tags that end the content once the reasoning is closed also stop the generation there, so the
        // dropped remainder is not decoded (and waited for) to EOS
        data.stops_after_reasoning = stray_ends;
        if (!uses_tools) {
            data.stops_after_reasoning.insert(data.stops_after_reasoning.end(), stray_ends_no_tools.begin(), stray_ends_no_tools.end());
        }

        // The sampler guard: the official weights sometimes end the turn with their very first token (EOG) or
        // inside an unfinished reasoning block / tool-call opener. These are the inputs it needs. A future
        // upstream parser change that stops filling them silently disarms the guard: tests/test-chat.cpp pins them.
        for (const auto & n : think_names) {
            data.no_empty_reply_inert.push_back("<" + n + ">");
            data.no_empty_reply_inert.push_back("</" + n + ">");
        }
        if (has_tools) {
            data.no_empty_reply_hold = { SECTION_START, SECTION_END, CALL_START, CALL_END, ARG_KEY, ARG_KEY_END,
                                         ARG_TYPE, ARG_TYPE_END, ARG_VAL, ARG_VAL_END };
            std::string gp = data.generation_prompt;
            gp.erase(gp.find_last_not_of(" \t\r\n") == std::string::npos ? 0 : gp.find_last_not_of(" \t\r\n") + 1);
            for (size_t i = 0; i + 1 < data.no_empty_reply_inert.size(); i += 2) {
                const auto & open = data.no_empty_reply_inert[i];
                if (gp.size() >= open.size() && gp.compare(gp.size() - open.size(), open.size(), open) == 0) {
                    data.no_empty_reply_open = data.no_empty_reply_inert[i + 1];
                }
            }
        }
        // one INFO line per process, for the deploy workflow's "K2 chat guard armed" log check
        static std::atomic<bool> logged{ false };
        if (!logged.exchange(true)) {
            LOG_INF("K2-Horizon parser: guard inert=%zu hold=%zu\n", data.no_empty_reply_inert.size(), data.no_empty_reply_hold.size());
        }
    }

    // A tool call may start before the thought is closed, so its opener ends the reasoning budget too. Only the full opener: a bare section tag can be prose.
    // The real closers stay first, the budget sampler forces them
    if (lenient && uses_tools) {
        data.thinking_end_tags.push_back(SECTION_START + "\n" + CALL_START);
    }

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt = GEN_PREFIX + THINK_START + "\n" + msg.reasoning_content;
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += THINK_END + msg.render_content();
        }

        data.prompt.append(data.generation_prompt);
    }

    data.parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto generation_prompt = p.literal(GEN_PREFIX);

        auto literals = [&](const std::vector<std::string> & tags) {
            auto c = p.choice();
            for (const auto & t : tags) {
                c |= p.literal(t);
            }
            return c;
        };

        // Kimi-form calls for the tools of this request: a complete call is a call wherever it shows up (also while
        // the model is still "thinking"); the lazy grammar only ever constrains the native form.
        std::optional<common_peg_parser> kimi_calls;
        std::optional<common_peg_parser> kimi_first;  // just the first call, up to its end tag (what ends reasoning)
        if (lenient && uses_tools && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_AUTO && !has_response_format) {
            common_peg_parser kimi_choice = p.choice();
            foreach_function(inputs.tools, [&](size_t, const json & tool) {
                const auto & function = tool.at("function");
                std::string  name     = function.at("name");
                auto open = p.tool_open(p.optional(p.literal("functions.")) + p.tool_name(p.literal(name)) +
                                        p.optional(p.literal(":") + p.chars("0-9", 1, -1)));
                auto sep  = p.choice({ p.literal("<|tool_call_argument_begin|>"), p.literal("<|sep|>"), p.eps() });
                auto args = p.tool_args(p.schema(p.json(), "kimi-tool-" + name + "-schema", common_chat_tool_parameters(function)));
                kimi_choice |= p.rule("kimi-tool-" + name,
                                      p.atomic(open + p.space() + sep + p.space() + args) + p.space() +
                                          p.tool_close(p.literal("<|tool_call_end|>")));
            });
            auto call  = p.literal("<|tool_call_begin|>") + p.space() + kimi_choice + p.space();
            auto calls = p.one_or_more(call);
            // only the first call is looked ahead at by the reasoning parser: waiting for the whole rest would stall it
            kimi_first = p.choice({ p.literal("<|tool_calls_section_begin|>") + p.space() + call, call });
            kimi_calls = p.choice({ p.literal("<|tool_calls_section_begin|>") + p.space() + calls +
                                        p.optional(p.literal("<|tool_calls_section_end|>") + p.space()),
                                    calls });
        }

        // A reasoning block: any effort's open tag (repeats of it are dropped), then the body up to any effort's close
        // tag. With tools offered, the start of a tool call also ends it, zero-width (the model sometimes starts its
        // call while still "thinking"); a complete Kimi-form call does as well. Only a real call start counts (the
        // section opener then the call tag, or the call tag then a JSON call or a tool name, whitespace allowed): a
        // bare call tag also shows up as prose in the thinking, and stays reasoning.
        auto call_start = p.choice();
        if (lenient && has_tools) {
            auto names = p.choice();
            foreach_function(inputs.tools, [&](size_t, const json & tool) {
                names |= p.literal(tool.at("function").at("name").get<std::string>());
            });
            call_start = p.choice({ p.literal(SECTION_START) + p.space() + p.literal(CALL_START),
                                    p.literal(CALL_START) + p.space() + p.literal("{"),
                                    p.literal(CALL_START) + names });
        }
        auto think_block = [&](bool tagged) {
            auto opening = literals(open_tags) + p.zero_or_more(p.space() + literals(open_tags)) + p.space();
            auto closers = literals(close_tags);
            std::vector<std::string> ends = close_tags;
            std::vector<std::string> call_tags;
            if (lenient && has_tools) {
                call_tags = { SECTION_START, CALL_START };
                ends.insert(ends.end(), call_tags.begin(), call_tags.end());
                closers |= p.peek(call_start);
            }
            auto body = [&](const std::vector<std::string> & stops, const common_peg_parser & closer) {
                auto text = p.until_one_of(stops);
                if (!call_tags.empty()) {
                    // a call tag that does not start a call is prose: keep scanning past it
                    text = text + p.zero_or_more(p.negate(call_start) + literals(call_tags) + p.until_one_of(stops));
                }
                return (tagged ? p.reasoning(text) : text) + closer;
            };
            auto plain = body(ends, closers);
            if (kimi_first && tagged) {
                auto stops = ends;
                stops.insert(stops.end(), kimi_openers.begin(), kimi_openers.end());
                return p.optional(p.choice({ opening + body(stops, closers | p.peek(*kimi_first)), opening + plain }));
            }
            return p.optional(opening + plain);
        };

        auto reasoning = extract_reasoning ? think_block(true) : p.eps();

        common_peg_parser root = p.eps();

        if (has_response_format) {
            // The answer must be bare JSON, so the think block is consumed even when it is not extracted
            auto thoughts = extract_reasoning ? reasoning : think_block(false);
            root = generation_prompt + (thoughts << p.content(p.schema(p.json(), "response-format", inputs.json_schema)));
        } else if (!uses_tools) {
            if (lenient) {
                // a call nobody can take is not content: the content ends at the first stray tag / call markup
                auto ends = stray_ends;
                ends.insert(ends.end(), stray_ends_no_tools.begin(), stray_ends_no_tools.end());
                root = generation_prompt + (reasoning << p.content(p.until_one_of(ends)) + p.optional(p.rest()) + p.end());
            } else {
                root = generation_prompt + (reasoning << p.content(p.rest()));
            }
        } else {
            auto tool_choice = p.choice();
            if (call_format == "json") {
                tool_choice = p.standard_json_tools(CALL_START, CALL_END, inputs.tools, false, true);
            } else {
                auto arg_close  = p.tool_arg_close(p.literal(ARG_VAL_END));
                auto arg_string = p.rule("xml-arg-string", p.through(p.tool_arg_string_value(p.until(ARG_VAL_END)), arg_close));

                // The models leave out <ifm|arg_type> even when asked for xml_typed
                auto arg_type = call_format == "xml_typed" ? p.optional(ARG_TYPE + p.until(ARG_TYPE_END) + ARG_TYPE_END + p.space()) : p.eps();

                // a block whose own end tag is missing still ends at the section end or at the next call
                auto close_peek = p.peek(p.space() + p.choice({ p.literal(CALL_END), p.literal(SECTION_END), p.literal(CALL_START) }));

                foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
                    const auto & function = tool.at("function");
                    std::string  name     = function.at("name");
                    const std::string tool_id = std::to_string(tool_index);

                    std::vector<common_peg_parser> required_args;
                    std::vector<common_peg_parser> optional_args;
                    foreach_parameter(function, [&](size_t param_index, const common_chat_schema_property & param, const common_chat_schema_document_ptr & doc) {
                        auto rule_name = "tool-" + tool_id + "-arg-" + std::to_string(param_index);
                        auto types     = param.schema->value_types();
                        auto arg_value = arg_string;
                        if (!types.has(common_chat_schema::TYPE_STRING)) {
                            arg_value = p.tool_arg_json_value(p.schema(p.json(), rule_name + "-schema", doc, *param.schema)) + arg_close;
                        }
                        if (types.has(common_chat_schema::TYPE_STRING) && !types.is_only(common_chat_schema::TYPE_STRING)) {
                            // The string alternative accepts any text, so only the parser needs the JSON alternatives.
                            auto json_value = p.choice();
                            if (types.has(common_chat_schema::TYPE_OBJECT)) {
                                json_value |= p.json_object();
                            }
                            if (types.has(common_chat_schema::TYPE_ARRAY)) {
                                json_value |= p.json_array();
                            }
                            if (types.has(common_chat_schema::TYPE_NUMBER) || types.has(common_chat_schema::TYPE_INTEGER)) {
                                json_value |= p.json_number();
                            }
                            if (types.has(common_chat_schema::TYPE_BOOLEAN)) {
                                json_value |= p.json_bool();
                            }
                            if (types.has(common_chat_schema::TYPE_NULL)) {
                                json_value |= p.json_null();
                            }
                            arg_value = p.gbnf(p.atomic(p.tool_arg_json_value(json_value) + arg_close) | arg_string, "xml-arg-string");
                        }

                        auto arg = p.space() + p.tool_arg(p.tool_arg_open(ARG_KEY + p.tool_arg_name(p.literal(param.name)) + ARG_KEY_END) <<
                                                          arg_type + ARG_VAL + arg_value);
                        (param.required ? required_args : optional_args).push_back(p.rule(rule_name, arg));
                    });

                    common_peg_parser args = p.eps();
                    if (lenient) {
                        // The model writes the arguments in whatever order it likes (an optional `path` before the
                        // required `pattern`, seen live): a required-first order made the whole call fail to parse and
                        // surface as `{`. Any order of any of the arguments; the client validates the required ones.
                        auto any_arg = p.choice();
                        for (const auto & a : required_args) { any_arg |= a; }
                        for (const auto & a : optional_args) { any_arg |= a; }
                        // At most one slot per parameter: an unbounded repeat let the model loop on one `<ifm|arg_key>` until
                        // max_tokens (the grammar never forced the call to close), the call was lost and the raw block leaked.
                        const int n_args = (int) (required_args.size() + optional_args.size());
                        args = n_args == 0 ? p.eps() : p.rule("tool-" + tool_id + "-args", p.repeat(any_arg, 0, n_args));
                    } else {
                        args = p.permute("tool-" + tool_id + "-args", required_args);
                        if (!optional_args.empty()) {
                            args = args + p.zero_or_more(p.choice(optional_args));
                        }
                    }

                    tool_choice |= p.rule("tool-" + tool_id, p.tool(
                        p.tool_open(CALL_START + p.tool_name(p.literal(name)) + "\n") + p.tool_args(args) +
                        p.tool_close(lenient ? close_peek : p.peek(p.space() + p.literal(CALL_END)))));
                });
            }

            // a call: its own end tag, or (lenient) the section end / the next call ends it
            auto call_end = lenient ? p.choice({ p.literal(CALL_END), p.peek(p.literal(SECTION_END)), p.peek(p.literal(CALL_START)) })
                                    : p.literal(CALL_END);
            auto unit     = call_format == "json" ? tool_choice : tool_choice + p.space() + call_end;
            auto calls    = (lenient || inputs.parallel_tool_calls) ? unit + p.zero_or_more(p.space() + unit) + p.space() : unit + p.space();

            if (required) {
                // The grammar forces the template's shape; a required call follows the reasoning directly
                if (!extract_reasoning) {
                    reasoning = p.content(think_block(false));
                }
                root = generation_prompt + (reasoning << p.trigger_rule("tool-calls", SECTION_START << calls << SECTION_END));
            } else {
                // a bare call block (no section opener) is a call too, and so is a section that is never closed
                auto tool_calls = lenient ?
                    p.trigger_rule("tool-calls", p.optional(p.literal(SECTION_START) + p.space()) + calls + p.optional(p.literal(SECTION_END) + p.space())) :
                    p.trigger_rule("tool-calls", p.repeat(SECTION_START << calls << SECTION_END, 0, 1));

                if (!lenient) {
                    root = generation_prompt + (reasoning << p.content(p.until(SECTION_START)) << tool_calls);
                } else {
                    // The content ends at a call (native block, bare block, Kimi form) or at a stray tag. Whatever follows
                    // a call is dropped. Where no call is attempted, a stray tag and everything after it is dropped; a
                    // call that fails to parse is not dropped -- the parse fails and lenient-fallback keeps the text.
                    std::vector<std::string> openers = { SECTION_START, CALL_START };
                    openers.insert(openers.end(), kimi_openers.begin(), kimi_openers.end());
                    std::vector<std::string> stops = openers;
                    stops.insert(stops.end(), stray_ends.begin(), stray_ends.end());

                    // stray tags before any content (a repeated close tag right after the reasoning) are skipped, not an end
                    auto lead = p.zero_or_more(p.space() + literals(stray_ends));
                    auto tail = p.optional(p.rest());

                    auto core = kimi_calls ? p.choice({ tool_calls, *kimi_calls }) : tool_calls;
                    auto tools_part = p.choice({ core + tail, p.negate(literals(openers)) + tail });
                    if (kimi_calls) {
                        // a Kimi opener that never became a call, followed by the native call
                        tools_part = p.choice({ tools_part, p.until_one_of({ SECTION_START, CALL_START }) + tool_calls + tail });
                    }
                    // a stray tag ends the content, but a call after it (a garbled restart that still calls) is a call
                    auto skip = p.optional(p.until_one_of(openers));
                    root = generation_prompt + (reasoning + lead + p.space() + p.optional(p.content(p.until_one_of(stops))) + skip + tools_part + p.end());
                }
            }
        }

        if (lenient) {
            // output that fits no shape above must never fail the turn (common_chat_peg_parse falls back to this
            // rule): keep the reasoning it can tell apart and hand back everything else as content
            p.rule("lenient-fallback", generation_prompt << (reasoning + p.space() + p.content(p.rest()) + p.end()));
        }
        return root;
    });

    if (include_grammar) {
        data.grammar_lazy = !(has_response_format || inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED);
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            data.parser.build_grammar(builder, data.grammar_lazy);
        });

        if (data.grammar_lazy) {
            data.grammar_triggers = {
                { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, SECTION_START },
            };
            if (lenient) {
                // a bare call block (no section opener) is constrained the same way
                data.grammar_triggers.push_back({ COMMON_GRAMMAR_TRIGGER_TYPE_WORD, CALL_START });
            }
        }
    }

    return data;
}
