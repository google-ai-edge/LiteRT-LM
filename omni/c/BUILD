"""Public C API for the Omni engine (kawai seam).

`litert-omni` is a standalone shared library beside `//c:litert-lm`: it links
the Omni C++ pipeline (engine + registry + the qwen3-asr registration) and
exports only the `litert_omni_*` C symbols. Keeping it separate means the
Conversation dylib never carries the Omni graph, and consumers that do not
transcribe never link it. The registration target is alwayslinked, which is
what pulls its link-time `RegisterSessionFactory` initializer into this
binary.
"""

package(default_visibility = ["//visibility:public"])

licenses(["notice"])

exports_files([
    "litert_omni_c_api_linux.lds",
    "omni_c_api.cc",
    "omni_c_api.h",
])

cc_library(
    name = "omni_c_api_headers",
    hdrs = ["omni_c_api.h"],
    includes = ["."],
)

cc_binary(
    name = "litert-omni",
    srcs = ["omni_c_api.cc"],
    # Used only on Linux and Android; see the default branch of `linkopts`.
    additional_linker_inputs = [":litert_omni_c_api_linux.lds"],
    copts = ["-fvisibility=hidden"],
    features = ["-legacy_whole_archive"],
    linkshared = 1,
    linkopts = select({
        "@platforms//os:macos": [
            # Export only the public C API symbols to hide internal C++ symbols.
            "-Wl,-exported_symbol,_litert_omni_*",
            # Remove unreachable code and data to reduce library size.
            "-Wl,-dead_strip",
            # Leave room in the Mach-O header so consumers can rewrite the
            # install name and rpaths with install_name_tool.
            "-Wl,-headerpad_max_install_names",
        ],
        "@platforms//os:ios": [
            "-Wl,-exported_symbol,_litert_omni_*",
            "-Wl,-dead_strip",
            "-Wl,-headerpad_max_install_names",
        ],
        "@platforms//os:windows": [],
        "//conditions:default": [
            "-Wl,--no-undefined",
            "-Wl,--gc-sections",
            "-Wl,-Bsymbolic",
            "-Wl,-rpath,$$ORIGIN",
            # DT_SONAME so consumers record liblitert-omni.so in DT_NEEDED
            # (required by Android's dynamic linker for verneed resolution —
            # see the liblitert-lm.so recipe in c/BUILD).
            "-Wl,-soname=liblitert-omni.so",
            "-Wl,--version-script=$(execpath :litert_omni_c_api_linux.lds)",
        ],
    }),
    deps = [
        ":omni_c_api_headers",
        "//omni:omni_engine",
        "//omni:omni_registry",
        "//omni:omni_session",
        "//omni/base:io_types",
        # alwayslink: its link-time factory registration is the only reason the
        # registry knows "qwen3-asr-*".
        "//omni/speech2text:qwen3_asr",
        "//runtime/proto:speech2text_session_config_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        # The umbrella `strings` target: this pinned absl declares no str_cat
        # target (only str_cat_test/str_cat_benchmark) and every omni package
        # pulls the umbrella — //omni:omni_runner proves the set.
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

# Sanity test: the shared library loads and its C symbols answer. No model
# involved — the model-run proof lives in the consumer's smoke.
cc_test(
    name = "omni_c_api_version_test",
    srcs = ["omni_c_api_version_test.c"],
    deps = [":litert-omni", ":omni_c_api_headers"],
)
