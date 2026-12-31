// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// How this package maps the file of a model. Windows charges a copy-on-write
// view of a file its whole size against the commit limit when the view is
// mapped (PAGE_WRITECOPY), so the package maps none: the look at the drafter
// of a model reads the resources that the engine passes to the creator, and
// the table of an embedder is mapped read-only.
//
// On Windows the views of a file are those of VirtualQuery(), on Linux those
// of /proc/self/maps, where the copy-on-write view is the private writable
// mapping. What is specific to Windows is expected there only.

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_litert_compiled_model_executor.h"
#include "runtime/executor/llm_litert_compiled_model_executor_factory.h"
#include "runtime/executor/nvidia/fast_embeddings.h"
#include "runtime/executor/nvidia/fast_embeddings_test_util.h"
#include "runtime/executor/nvidia/host_test_util.h"
#include "runtime/executor/nvidia/prefill_host.h"
#include "runtime/executor/nvidia/speculative_backend.h"
#include "runtime/executor/nvidia/speculative_drafter_kind.h"
#include "runtime/executor/nvidia/stateful_mtp/fake_model_test_utils.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "schema/core/litertlm_header_schema_generated.h"
#include "schema/core/litertlm_writer.h"

#if defined(_WIN32)
#include <windows.h>
// Follows windows.h.
#include <psapi.h>
#endif  // defined(_WIN32)

namespace litert::lm::nvidia {
namespace {

using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::SizeIs;

// A view of a file in the address space of the process.
struct FileView {
  // Copy-on-write: Windows charges its size against the commit limit.
  bool copy_on_write = false;
  // Read-only, in every part.
  bool read_only = false;
  // Where it is and how it is protected, for the messages of the tests.
  std::string description;
};

#if defined(_WIN32)

bool IsCopyOnWrite(DWORD protection) {
  protection &= 0xff;
  return protection == PAGE_WRITECOPY || protection == PAGE_EXECUTE_WRITECOPY;
}

// The views of the files whose names end in `file_name`: for each allocation
// of mapped pages, the protection that it was mapped with and those of its
// regions now.
std::vector<FileView> ViewsOfFile(const std::string& file_name) {
  const std::wstring wide_name(file_name.begin(), file_name.end());
  std::map<void*, FileView> views;
  MEMORY_BASIC_INFORMATION region;
  const char* address = nullptr;
  while (VirtualQuery(address, &region, sizeof(region)) == sizeof(region)) {
    const char* next =
        static_cast<const char*>(region.BaseAddress) + region.RegionSize;
    if (region.State == MEM_COMMIT && region.Type == MEM_MAPPED) {
      wchar_t mapped_name[4096];
      const DWORD length =
          K32GetMappedFileNameW(GetCurrentProcess(), region.BaseAddress,
                                mapped_name, std::size(mapped_name));
      const std::wstring mapped(mapped_name, length);
      if (mapped.size() >= wide_name.size() &&
          mapped.compare(mapped.size() - wide_name.size(), wide_name.size(),
                         wide_name) == 0) {
        const auto [view, is_new] = views.try_emplace(region.AllocationBase);
        if (is_new) {
          view->second.read_only = region.AllocationProtect == PAGE_READONLY;
          view->second.description = absl::StrCat(
              "allocation protection ", region.AllocationProtect, ", regions:");
        }
        absl::StrAppend(&view->second.description, " ", region.RegionSize,
                        " bytes with protection ", region.Protect, ";");
        view->second.copy_on_write |= IsCopyOnWrite(region.AllocationProtect) ||
                                      IsCopyOnWrite(region.Protect);
        view->second.read_only &= (region.Protect & 0xff) == PAGE_READONLY;
      }
    }
    if (next <= address) {
      break;
    }
    address = next;
  }
  std::vector<FileView> result;
  for (const auto& [base, view] : views) {
    result.push_back(view);
  }
  return result;
}

#else  // !defined(_WIN32)

// The views of the files whose names end in `file_name`: the mappings of
// /proc/self/maps, with their permissions.
std::vector<FileView> ViewsOfFile(const std::string& file_name) {
  std::vector<FileView> views;
  std::ifstream maps("/proc/self/maps");
  std::string line;
  while (std::getline(maps, line)) {
    if (!absl::EndsWith(line, file_name)) {
      continue;
    }
    std::istringstream fields(line);
    std::string range;
    std::string permissions;
    fields >> range >> permissions;
    if (permissions.size() != 4) {
      ADD_FAILURE() << "Unexpected line of /proc/self/maps: " << line;
      continue;
    }
    views.push_back(FileView{
        .copy_on_write = permissions[1] == 'w' && permissions[3] == 'p',
        .read_only = permissions[1] == '-',
        .description = line});
  }
  return views;
}

#endif  // defined(_WIN32)

int NumCopyOnWrite(const std::vector<FileView>& views) {
  int count = 0;
  for (const FileView& view : views) {
    count += view.copy_on_write ? 1 : 0;
  }
  return count;
}

int NumReadOnly(const std::vector<FileView>& views) {
  int count = 0;
  for (const FileView& view : views) {
    count += view.read_only ? 1 : 0;
  }
  return count;
}

// The views, one on a line.
std::string Describe(const std::vector<FileView>& views) {
  std::string text = absl::StrCat(views.size(), " views");
  for (const FileView& view : views) {
    absl::StrAppend(&text, "\n  ", view.description);
  }
  return text;
}

std::string BytesOfFile(const std::string& path) {
  std::ifstream stream(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(stream),
                     std::istreambuf_iterator<char>());
}

// Writes a model file with the fake base model and the fake drafter of the
// stateful MTP kind, under the name `file_name`, and gives its path.
void WriteModelWithADrafter(const std::string& file_name, std::string& path) {
  path = (std::filesystem::path(::testing::TempDir()) / file_name).string();
  std::ofstream(path, std::ios::binary | std::ios::trunc).close();
  ASSERT_OK_AND_ASSIGN(ScopedFile file, ScopedFile::OpenWritable(path));
  ASSERT_OK_AND_ASSIGN(schema::LitertlmWriter writer,
                       schema::LitertlmWriter::Create(file));
  const std::vector<std::pair<proto::LlmMetadata::TfLiteModelType, std::string>>
      models = {
          {proto::LlmMetadata::TF_LITE_PREFILL_DECODE, "fake_base.tflite"},
          {proto::LlmMetadata::TF_LITE_MTP_DRAFTER,
           "fake_drafter_exact.tflite"},
  };
  for (const auto& [type, model_file] : models) {
    const std::string bytes = BytesOfFile(FakeModelPath(model_file));
    ASSERT_THAT(bytes, Not(IsEmpty()));
    ASSERT_OK_AND_ASSIGN(
        schema::LitertlmWriter::Section section,
        writer.BeginSection(
            schema::AnySectionDataType_TFLiteModel,
            {{"model_type", proto::LlmMetadata::TfLiteModelType_Name(type)}}));
    ASSERT_OK(section.Append(bytes));
    ASSERT_OK(section.Finish());
  }
  ASSERT_OK(writer.Finish(/*system_metadata=*/{}));
}

// A request of a run on NVIDIA's route that asks for speculative decoding.
SpeculativeBackendRequest NvidiaRequest() {
  return SpeculativeBackendRequest{.backend = Backend::NPU,
                                   .mode = SpeculativeDecodingMode::kOn,
                                   .has_nvidia_dispatch_library = true};
}

// The control: the test sees the copy-on-write views that it says the package
// does not map. The resources of a model that is opened the default way have
// one.
TEST(SpeculativeBackendMappingTest, SeesTheCopyOnWriteViewsOfAModelFile) {
  const std::string file_name = "mapping_test_control.litertlm";
  std::string path;
  ASSERT_NO_FATAL_FAILURE(WriteModelWithADrafter(file_name, path));
  ASSERT_THAT(ViewsOfFile(file_name), IsEmpty());

  ASSERT_OK_AND_ASSIGN(const ModelAssets model_assets,
                       ModelAssets::Create(path));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModelResources> resources,
                       BuildLiteRtCompiledModelResources(model_assets));
  ASSERT_OK(resources->GetTFLiteModel(proto::LlmMetadata::TF_LITE_MTP_DRAFTER));

  const std::vector<FileView> views = ViewsOfFile(file_name);
  EXPECT_THAT(views, Not(IsEmpty()));
  EXPECT_GE(NumCopyOnWrite(views), 1) << Describe(views);
}

// The look at the drafter of a model reads the resources of the engine, and
// maps nothing of the file itself.
TEST(SpeculativeBackendMappingTest, TheLookAtTheDrafterMapsNothing) {
  const std::string file_name = "mapping_test_drafter.litertlm";
  std::string path;
  ASSERT_NO_FATAL_FAILURE(WriteModelWithADrafter(file_name, path));
  ASSERT_THAT(ViewsOfFile(file_name), IsEmpty());

  // The resources of the model as the engine builds them for the NPU route.
  ASSERT_OK_AND_ASSIGN(const ModelAssets model_assets,
                       ModelAssets::Create(path));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ModelResources> resources,
      BuildLiteRtCompiledModelResources(
          model_assets, /*enable_file_backed_model_loading=*/false,
          /*enable_file_backed_for_aot_npu=*/true));
#if defined(_WIN32)
  // On Windows that is one view of the whole file.
  ASSERT_THAT(ViewsOfFile(file_name), SizeIs(1));
#else
  // Elsewhere the resources map the section of a model when it is first
  // asked for. The drafter is asked for here, so that what the look maps
  // itself is told apart from that.
  ASSERT_OK(resources->GetTFLiteModel(proto::LlmMetadata::TF_LITE_MTP_DRAFTER));
#endif  // defined(_WIN32)
  const std::vector<FileView> before = ViewsOfFile(file_name);
  ASSERT_THAT(before, Not(IsEmpty()));

  // The look read the drafter model: it is of a built-in kind.
  const std::vector<SpeculativeDrafterKind> kinds =
      BuiltinSpeculativeDrafterKinds();
  ASSERT_EQ(ChooseSpeculativeBackendExecutor(
                NvidiaRequest(), PrefillHostOptions(), *resources, kinds),
            SpeculativeBackendChoice::kSpeculativeDrafterExecutor);
  const SpeculativeDrafterKind* kind =
      ShouldUseSpeculativeBackend(NvidiaRequest(), *resources, kinds);
  ASSERT_NE(kind, nullptr);
  EXPECT_EQ(kind->name, "stateful_mtp");

  const std::vector<FileView> after = ViewsOfFile(file_name);
  SCOPED_TRACE(absl::StrCat("Before the look: ", Describe(before),
                            "\nAfter the look: ", Describe(after)));
  EXPECT_EQ(after.size(), before.size());
  EXPECT_EQ(NumCopyOnWrite(after), NumCopyOnWrite(before));
  EXPECT_EQ(NumReadOnly(after), NumReadOnly(before));
#if defined(_WIN32)
  // Still the one view of the file, with no new mapping added.
  EXPECT_THAT(after, SizeIs(1));
#endif  // defined(_WIN32)
}

// The table of an embedder that is in a section of the model's file is mapped
// read-only.
TEST(SpeculativeBackendMappingTest, TheTableOfAnEmbedderIsMappedReadOnly) {
  TestModels models = FastModels();
  models.text =
      BuildFakeTextEmbedder(/*external=*/true, &models.text_external_bytes);
  ASSERT_THAT(models.text_external_bytes, Not(IsEmpty()));
  ASSERT_OK_AND_ASSIGN(auto resources,
                       TestModelResources::Create(std::move(models)));
  const std::string file_name =
      std::filesystem::path(resources->file_path()).filename().string();
  ASSERT_THAT(file_name, Not(IsEmpty()));

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LlmExecutor> executor,
                       CreateLlmLiteRtCompiledModelExecutor(FakeBaseSettings(),
                                                            env, *resources));
  auto* stock =
      dynamic_cast<LlmLiteRtCompiledModelExecutorBase*>(executor.get());
  ASSERT_NE(stock, nullptr);
  const std::vector<FileView> before = ViewsOfFile(file_name);

  const FastEmbeddings fast = ApplyFastEmbeddings(*stock, *resources);

  // The embedder program computes the text embedder: it read the table.
  EXPECT_TRUE(fast.text);
  const std::vector<FileView> after = ViewsOfFile(file_name);
  SCOPED_TRACE(
      absl::StrCat("Before: ", Describe(before), "\nAfter: ", Describe(after)));
  // The table is mapped out of the file.
  EXPECT_GT(after.size(), before.size());
#if defined(_WIN32)
  // Read-only: no copy-on-write view is added to those of the stock executor.
  EXPECT_EQ(NumCopyOnWrite(after), NumCopyOnWrite(before));
  EXPECT_GE(NumReadOnly(after), NumReadOnly(before) + 1);
#endif  // defined(_WIN32)
  // (Elsewhere the mapping of a file is private and writable whatever access
  // is asked for, and costs nothing until it is written to.)

  // And the model runs with it.
  ASSERT_OK(StartGreedyContext(*executor));
  ASSERT_OK(PrefillTokens(*executor, FakePrompt(20)));
  ASSERT_OK(DecodeTokens(*executor, 8));
}

}  // namespace
}  // namespace litert::lm::nvidia
