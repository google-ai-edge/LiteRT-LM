# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# [Google-internal load of `cc_library`]
load("@build_bazel_rules_apple//apple:apple.bzl", "apple_universal_binary")
load("@build_bazel_rules_apple//apple:apple.bzl", "apple_xcframework")
load("@build_bazel_rules_apple//apple:ios.bzl", "ios_unit_test")
load("@build_bazel_rules_apple//apple:macos.bzl", "macos_dylib")
load("@build_bazel_rules_swift//swift:swift.bzl", "swift_interop_hint")
load("@build_bazel_rules_swift//swift:swift.bzl", "swift_library")

package(default_visibility = ["//visibility:public"])

LITERT_LM_SWIFT_SRCS = [
    "Benchmark.swift",
    "Config.swift",
    "Conversation.swift",
    "EmbeddingEngine.swift",
    "EmbeddingEngineConfig.swift",
    "Engine.swift",
    "ExecutorStats.swift",
    "ExperimentalFlags.swift",
    "LiteRTLMError.swift",
    "Message.swift",
    "ModelInfo.swift",
    "ModelSync.swift",
    "ResponseFormat.swift",
    "Session.swift",
    "Tool.swift",
    "ToolChoice.swift",
    "ToolManager.swift",
]

# The sources of the Swift API, e.g. to package them with the CLiteRTLM xcframework as a SwiftPM
# package.
filegroup(
    name = "LiteRT_LM_Swift_srcs",
    srcs = LITERT_LM_SWIFT_SRCS,
)

# Swift API for LiteRT LM.
swift_library(
    name = "LiteRT_LM_Swift",
    srcs = LITERT_LM_SWIFT_SRCS,
    copts = ["-enable-testing"],
    features = ["-swift.enable_v6"],
    module_name = "LiteRTLM",
    deps = [



        "@litert//litert/cc/options:litert_cpu_options",
        "@litert//litert/cc/options:litert_google_tensor_options",
        "@litert//litert/cc/options:litert_gpu_options",
        "@litert//litert/cc/options:litert_intel_openvino_options",
        "@litert//litert/cc/options:litert_mediatek_options",
        "@litert//litert/cc/options:litert_qualcomm_options",
        "@litert//litert/cc/options:litert_samsung_options",
        "//c:engine",
    ],
)

# Swift library containing test sources for Engine.
swift_library(
    name = "LiteRT_LM_EngineTestsLib",
    testonly = True,
    srcs = ["EngineTests.swift"],
    # The tests that enable YNNPACK expect it to work only in builds that have it.
    copts = ["-enable-testing"] + select({
        "@litert//litert/build_common:litert_enable_ynnpack": ["-DLITERT_HAS_YNNPACK"],
        "//conditions:default": [],
    }),
    data = ["//runtime/testdata"],
    features = ["-swift.enable_v6"],
    deps = [
        ":LiteRT_LM_Swift",

    ],
)

# Swift library containing test sources for Conversation.
swift_library(
    name = "LiteRT_LM_ConversationTestsLib",
    testonly = True,
    srcs = ["ConversationTests.swift"],
    copts = ["-enable-testing"],
    data = ["//runtime/testdata"],
    features = ["-swift.enable_v6"],
    deps = [
        ":LiteRT_LM_Swift",

        "//c:engine",
    ],
)

# Swift library containing test sources for Session.
swift_library(
    name = "LiteRT_LM_SessionTestsLib",
    testonly = True,
    srcs = ["SessionTests.swift"],
    copts = ["-enable-testing"],
    data = ["//runtime/testdata"],
    features = ["-swift.enable_v6"],
    deps = [
        ":LiteRT_LM_Swift",

        "//c:engine",
    ],
)

# Swift library containing test sources for Tool.
swift_library(
    name = "LiteRT_LM_ToolTestsLib",
    testonly = True,
    srcs = ["ToolTests.swift"],
    copts = ["-enable-testing"],
    data = ["//runtime/testdata"],
    deps = [
        ":LiteRT_LM_Swift",

    ],
)

# Swift library containing test sources for Message.
swift_library(
    name = "LiteRT_LM_MessageTestsLib",
    testonly = True,
    srcs = ["MessageTests.swift"],
    copts = ["-enable-testing"],
    data = ["//runtime/testdata:end_of_turn_json"],
    deps = [
        ":LiteRT_LM_Swift",

    ],
)

C_LITERT_LM_PUBLIC_HDRS = [
    "//c:api_export.h",
    "//c:conversation.h",
    "//c:decision_engine.h",
    "//c:embedding_engine.h",
    "//c:engine.h",
    "//c:error_reporter.h",
    "//c:experimental.h",
    "//c:model_info.h",
    "//c:model_sync.h",
]

swift_interop_hint(
    name = "CLiteRTLM_swift_hint",
    module_name = "CLiteRTLM",
)

cc_library(
    name = "CLiteRTLM_objc",
    hdrs = C_LITERT_LM_PUBLIC_HDRS,
    aspect_hints = [":CLiteRTLM_swift_hint"],
    deps = [
        "//c:engine",
    ],
)

apple_xcframework(
    name = "CLiteRTLM",
    bundle_id = "com.google.odml.litertlm.CLiteRTLM",
    features = ["exported_symbols"],
    infoplists = ["Info.plist"],
    ios = {
        "simulator": [
            "arm64",
        ],
        "device": [
            "arm64",
        ],
    },
    linkopts = ["-headerpad_max_install_names"],
    minimum_os_versions = {
        "ios": "15.0",
    },
    public_hdrs = C_LITERT_LM_PUBLIC_HDRS,
    deps = [
        ":CLiteRTLM_objc",
    ],
)

macos_dylib(
    name = "CLiteRTLM_dylib",
    features = ["exported_symbols"],
    linkopts = [
        "-undefined dynamic_lookup",
        "-install_name @rpath/libCLiteRTLM_mac.dylib",
        "-headerpad_max_install_names",
    ],
    minimum_os_version = "12.0",
    visibility = ["//visibility:public"],
    deps = [":CLiteRTLM_objc"],
)

apple_universal_binary(
    name = "CLiteRTLM_universal",
    binary = ":CLiteRTLM_dylib",
    forced_cpus = [
        "arm64",
        "x86_64",
    ],
    minimum_os_version = "12.0",
    platform_type = "macos",
)

genrule(
    name = "CLiteRTLM_mac",
    srcs = [
        ":CLiteRTLM_universal",
    ] + C_LITERT_LM_PUBLIC_HDRS,
    outs = ["CLiteRTLM_mac.zip"],
    cmd = """
       mkdir -p CLiteRTLM_mac/Headers/CLiteRTLM
       # Copy the universal dylib
       cp $(execpath :CLiteRTLM_universal) CLiteRTLM_mac/libCLiteRTLM_mac.dylib
       # Copy the headers
       cp $(execpath //c:api_export.h) CLiteRTLM_mac/Headers/CLiteRTLM/
       cp $(execpath //c:conversation.h) CLiteRTLM_mac/Headers/CLiteRTLM/
       cp $(execpath //c:decision_engine.h) CLiteRTLM_mac/Headers/CLiteRTLM/
       cp $(execpath //c:embedding_engine.h) CLiteRTLM_mac/Headers/CLiteRTLM/
       cp $(execpath //c:engine.h) CLiteRTLM_mac/Headers/CLiteRTLM/
       cp $(execpath //c:error_reporter.h) CLiteRTLM_mac/Headers/CLiteRTLM/
       cp $(execpath //c:experimental.h) CLiteRTLM_mac/Headers/CLiteRTLM/
       cp $(execpath //c:model_info.h) CLiteRTLM_mac/Headers/CLiteRTLM/
       cp $(execpath //c:model_sync.h) CLiteRTLM_mac/Headers/CLiteRTLM/
       # Create module map
       cat << 'EOF' > CLiteRTLM_mac/Headers/CLiteRTLM/module.modulemap
module CLiteRTLM {
   header "api_export.h"
   header "conversation.h"
   header "decision_engine.h"
   header "embedding_engine.h"
   header "engine.h"
   header "error_reporter.h"
   header "experimental.h"
   header "model_info.h"
   header "model_sync.h"
   export *
}
EOF
       # Zip it all up
       zip -r $@ CLiteRTLM_mac
    """,
    visibility = ["//visibility:public"],
)

ios_unit_test(
    name = "LiteRT_LM_Engine_Tests",
    data = [
        "//runtime/testdata",
    ],
    minimum_os_version = "15.0",
    requires_booted_simulator = True,
    # The ios_unit_test depends on the swift_library containing the test code.
    deps = [
        ":LiteRT_LM_EngineTestsLib",
    ],
)

ios_unit_test(
    name = "LiteRT_LM_Conversation_Tests",
    data = [
        "//runtime/testdata",
    ],
    minimum_os_version = "15.0",
    # The ios_unit_test depends on the swift_library containing the test code.
    deps = [
        ":LiteRT_LM_ConversationTestsLib",
    ],
)

ios_unit_test(
    name = "LiteRT_LM_Session_Tests",
    data = [
        "//runtime/testdata",
    ],
    minimum_os_version = "15.0",
    # The ios_unit_test depends on the swift_library containing the test code.
    deps = [
        ":LiteRT_LM_SessionTestsLib",
    ],
)

ios_unit_test(
    name = "LiteRT_LM_Tool_Tests",
    data = [
        "//runtime/testdata",
    ],
    minimum_os_version = "15.0",
    # The ios_unit_test depends on the swift_library containing the test code.
    deps = [
        ":LiteRT_LM_ToolTestsLib",
    ],
)

ios_unit_test(
    name = "LiteRT_LM_Message_Tests",
    data = ["//runtime/testdata:end_of_turn_json"],
    minimum_os_version = "15.0",
    # The ios_unit_test depends on the swift_library containing the test code.
    deps = [
        ":LiteRT_LM_MessageTestsLib",
    ],
)

# Swift library containing test sources for ModelInfo.
swift_library(
    name = "LiteRT_LM_ModelInfoTestsLib",
    testonly = True,
    srcs = ["ModelInfoTests.swift"],
    copts = ["-enable-testing"],
    data = ["//runtime/testdata"],
    deps = [
        ":LiteRT_LM_Swift",

    ],
)

ios_unit_test(
    name = "LiteRT_LM_ModelInfo_Tests",
    data = [
        "//runtime/testdata",
    ],
    minimum_os_version = "15.0",
    # The ios_unit_test depends on the swift_library containing the test code.
    deps = [
        ":LiteRT_LM_ModelInfoTestsLib",
    ],
)

# Swift library containing test sources for EmbeddingEngine.
swift_library(
    name = "LiteRT_LM_EmbeddingEngineTestsLib",
    testonly = True,
    srcs = ["EmbeddingEngineTests.swift"],
    data = ["//runtime/testdata"],
    deps = [
        ":LiteRT_LM_Swift",

    ],
)

ios_unit_test(
    name = "LiteRT_LM_EmbeddingEngine_Tests",
    data = [
        "//runtime/testdata",
    ],
    minimum_os_version = "15.0",
    # The ios_unit_test depends on the swift_library containing the test code.
    deps = [
        ":LiteRT_LM_EmbeddingEngineTestsLib",
    ],
)

# Swift library containing test sources for ModelSync.
swift_library(
    name = "LiteRT_LM_ModelSyncTestsLib",
    testonly = True,
    srcs = ["ModelSyncTests.swift"],
    copts = ["-enable-testing"],
    data = ["//runtime/testdata"],
    deps = [
        ":LiteRT_LM_Swift",


    ],
)

ios_unit_test(
    name = "LiteRT_LM_ModelSync_Tests",
    data = [
        "//runtime/testdata",
    ],
    minimum_os_version = "15.0",
    # The ios_unit_test depends on the swift_library containing the test code.
    deps = [
        ":LiteRT_LM_ModelSyncTestsLib",
    ],
)
