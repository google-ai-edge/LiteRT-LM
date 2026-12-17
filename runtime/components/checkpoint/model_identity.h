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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_CHECKPOINT_MODEL_IDENTITY_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_CHECKPOINT_MODEL_IDENTITY_H_

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/proto/checkpoint_manifest.pb.h"
#include "runtime/util/scoped_file.h"

namespace litert::lm {

// Returns the identity of the model file in `model_file`, which must be open
// for reading. A checkpoint stores the identity of the model it was made with,
// so that it is only loaded into a session that runs the same model.
//
// The identity is the size of the file and a checksum over samples of its
// content, as the scheme SCHEME_SAMPLED_BLOCKS_V1 of
// `proto::CheckpointManifest::ModelIdentity` documents. Computing it reads at
// most 128 KiB, whatever the size of the file.
//
// The identity is not a hash of the whole file: two files of the same size
// that differ only between the samples get the same identity. Model files
// that differ, such as two sets of weights for one architecture, differ
// throughout, so this is not expected to happen by accident. It does not
// protect against a file that was crafted to match.
absl::StatusOr<proto::CheckpointManifest::ModelIdentity> ComputeModelIdentity(
    const ScopedFile& model_file);

// Same as `ComputeModelIdentity()`, for a model whose file content is in
// memory as `model_buffer`. A buffer and a file with the same bytes get the
// same identity.
proto::CheckpointManifest::ModelIdentity ComputeModelIdentityFromBuffer(
    absl::string_view model_buffer);

// Returns true if `a` and `b` identify the same model file. Identities never
// match if they were computed with different schemes, have no scheme, or have
// a scheme that this code does not know.
bool IsSameModel(const proto::CheckpointManifest::ModelIdentity& a,
                 const proto::CheckpointManifest::ModelIdentity& b);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_COMPONENTS_CHECKPOINT_MODEL_IDENTITY_H_
