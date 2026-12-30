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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_BASE_CUSTOM_MODEL_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_BASE_CUSTOM_MODEL_UTILS_H_

#include <optional>
#include <type_traits>
#include <utility>

#include "google/protobuf/any.pb.h"
#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "google/protobuf/message_lite.h"  // from @com_google_protobuf

namespace litert::omni {
namespace internal {

using MessageLite = ::google::protobuf::MessageLite;

// SFINAE overloads that extract the mutable `*ModelType` submessage pointer
// from each supported Omni capability metadata proto (`Any2AnyMetadata`,
// `Text2ImageMetadata`, `Text2SpeechMetadata`, and `Speech2TextMetadata`).
// Used by the two-argument `ResolveAndUnpackCustomMetadata` overload to
// auto-discover the capability's model-type field without an explicit accessor.
template <typename MetadataProtoT>
auto MutableModelTypePtr(MetadataProtoT& meta, int)
    -> decltype(meta.mutable_any2any_model_type()) {
  return meta.mutable_any2any_model_type();
}
template <typename MetadataProtoT>
auto MutableModelTypePtr(MetadataProtoT& meta, int)
    -> decltype(meta.mutable_image_gen_model_type()) {
  return meta.mutable_image_gen_model_type();
}
template <typename MetadataProtoT>
auto MutableModelTypePtr(MetadataProtoT& meta, int)
    -> decltype(meta.mutable_tts_model_type()) {
  return meta.mutable_tts_model_type();
}
template <typename MetadataProtoT>
auto MutableModelTypePtr(MetadataProtoT& meta, int)
    -> decltype(meta.mutable_asr_model_type()) {
  return meta.mutable_asr_model_type();
}

}  // namespace internal

// Packs `default_proto` into `model_type.custom_model` when the `model_type`
// oneof has no arm set (`MODEL_TYPE_NOT_SET`). Leaves `model_type` untouched
// when any built-in or `custom_model` arm is already populated.
//
// `ModelTypeT` must be one of the Omni `*ModelType` protos defining a
// `oneof model_type` with a `google.protobuf.Any custom_model` field (e.g.,
// `Any2AnyModelType`, `ImageGenModelType`, `Speech2TextModelType`, or
// `Text2SpeechModelType`).
//
// args
// - model_type: Target `*ModelType` proto message to populate if unset.
// - default_proto: Custom proto payload to pack when `model_type` is unset.
//
// returns
// - absl::OkStatus() on success (including when already populated), or
//   absl::InternalError if packing fails.
template <typename ProtoT, typename ModelTypeT>
absl::Status EnsureDefaultCustomModel(ModelTypeT& model_type,
                                      const ProtoT& default_proto = {}) {
  if (model_type.model_type_case() != ModelTypeT::MODEL_TYPE_NOT_SET) {
    return absl::OkStatus();
  }
  if (!model_type.mutable_custom_model()->PackFrom(default_proto)) {
    model_type.clear_custom_model();
    return absl::InternalError(absl::StrCat(
        "Failed to pack default ", default_proto.GetTypeName(), " proto into ",
        model_type.GetTypeName(), ".custom_model."));
  }
  return absl::OkStatus();
}

// Unpacks `model_type.custom_model` as `ProtoT`.
//
// `ModelTypeT` must be one of the Omni `*ModelType` protos defining a
// `oneof model_type` with a `google.protobuf.Any custom_model` field.
//
// args
// - model_type: Source `*ModelType` proto message to inspect.
//
// returns
// - `std::nullopt` if no `model_type` arm is set (`MODEL_TYPE_NOT_SET`).
// - Unpacked `ProtoT` if `custom_model` is set and holds a valid `ProtoT`.
// - `absl::InvalidArgumentError` if a different `model_type` arm is set or if
//   unpacking `custom_model` as `ProtoT` fails.
template <typename ProtoT, typename ModelTypeT>
absl::StatusOr<std::optional<ProtoT>> UnpackCustomModel(
    const ModelTypeT& model_type) {
  if (model_type.model_type_case() == ModelTypeT::MODEL_TYPE_NOT_SET) {
    return std::optional<ProtoT>(std::nullopt);
  }
  ProtoT proto;
  if (!model_type.has_custom_model()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Expected ", model_type.GetTypeName(),
                     ".custom_model packing ", proto.GetTypeName(), "."));
  }
  if (!model_type.custom_model().UnpackTo(&proto)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Failed to unpack ", model_type.GetTypeName(), ".custom_model as ",
        proto.GetTypeName(), " (got type_url='",
        model_type.custom_model().type_url(), "')."));
  }
  return std::optional<ProtoT>(std::move(proto));
}

// Resolved capability metadata paired with its unpacked custom model proto.
template <typename MetadataProtoT, typename CustomProtoT>
struct ResolvedCustomMetadata {
  MetadataProtoT metadata;
  CustomProtoT custom;
};

// Merges optional `metadata` into `MetadataProtoT`, populates
// `custom_model` with `default_custom` if unset via `EnsureDefaultCustomModel`,
// and unpacks `CustomProtoT` using `mutable_model_type_fn` to access the
// `ModelType` field on `MetadataProtoT`.
template <
    typename MetadataProtoT, typename CustomProtoT, typename ModelTypeAccessor,
    std::enable_if_t<std::is_invocable_v<ModelTypeAccessor&, MetadataProtoT&>,
                     int> = 0>
absl::StatusOr<ResolvedCustomMetadata<MetadataProtoT, CustomProtoT>>
ResolveAndUnpackCustomMetadata(
    const internal::MessageLite* absl_nullable metadata,
    ModelTypeAccessor mutable_model_type_fn,
    const CustomProtoT& default_custom = {}) {
  MetadataProtoT resolved;
  if (metadata != nullptr) {
    if (metadata->GetTypeName() != resolved.GetTypeName()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Expected metadata proto of type ", resolved.GetTypeName(), ", got ",
          metadata->GetTypeName(), "."));
    }
    resolved.CheckTypeAndMergeFrom(*metadata);
  }
  auto* model_type = mutable_model_type_fn(resolved);
  ABSL_RETURN_IF_ERROR(EnsureDefaultCustomModel(*model_type, default_custom));
  ABSL_ASSIGN_OR_RETURN(std::optional<CustomProtoT> unpacked,
                        UnpackCustomModel<CustomProtoT>(*model_type));
  if (!unpacked.has_value()) {
    return absl::InternalError(
        absl::StrCat("Failed to populate default custom model on ",
                     resolved.GetTypeName(), "."));
  }
  return ResolvedCustomMetadata<MetadataProtoT, CustomProtoT>{
      .metadata = std::move(resolved),
      .custom = *std::move(unpacked),
  };
}

// Convenience overload of `ResolveAndUnpackCustomMetadata` that auto-discovers
// `any2any_model_type`, `image_gen_model_type`, `tts_model_type`, or
// `asr_model_type` on standard Omni capability metadata protos.
template <typename MetadataProtoT, typename CustomProtoT>
absl::StatusOr<ResolvedCustomMetadata<MetadataProtoT, CustomProtoT>>
ResolveAndUnpackCustomMetadata(
    const internal::MessageLite* absl_nullable metadata,
    const CustomProtoT& default_custom = {}) {
  return ResolveAndUnpackCustomMetadata<MetadataProtoT, CustomProtoT>(
      metadata,
      [](MetadataProtoT& m) { return internal::MutableModelTypePtr(m, 0); },
      default_custom);
}

}  // namespace litert::omni

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_BASE_CUSTOM_MODEL_UTILS_H_
