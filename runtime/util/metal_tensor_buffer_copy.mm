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

#include "runtime/util/metal_tensor_buffer_copy.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <TargetConditionals.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <variant>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_any.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_environment_options.h"  // from @litert
#include "litert/cc/litert_event.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "runtime/util/tensor_buffer_util.h"

namespace litert::lm {
namespace {

bool IsMetalBufferType(::litert::TensorBufferType type) {
  return type == ::litert::TensorBufferType::kMetalBuffer ||
         type == ::litert::TensorBufferType::kMetalBufferFp16 ||
         type == ::litert::TensorBufferType::kMetalBufferPacked;
}

void* ExtractPointerFromVariant(const ::litert::LiteRtVariant& variant) {
  if (const auto* ptr_val = std::get_if<void*>(&variant)) {
    return *ptr_val;
  }
  if (const auto* const_ptr_val = std::get_if<const void*>(&variant)) {
    return const_cast<void*>(*const_ptr_val);
  }
  if (const auto* int_val = std::get_if<int64_t>(&variant)) {
    return reinterpret_cast<void*>(static_cast<intptr_t>(*int_val));
  }
  return nullptr;
}

id<MTLBuffer> AsMtlBuffer(const ::litert::TensorBuffer& buffer) {
  auto handle = buffer.GetMetalBuffer();
  if (!handle || *handle == nullptr) {
    return nil;
  }
  id<NSObject> obj = (__bridge id<NSObject>)(*handle);
  if (![obj conformsToProtocol:@protocol(MTLBuffer)]) {
    return nil;
  }
  return (id<MTLBuffer>)obj;
}

absl::Status WaitTensorBufferEventIfPresent(const ::litert::TensorBuffer& buffer) {
  if (!buffer.HasEvent()) {
    return absl::OkStatus();
  }
  LITERT_ASSIGN_OR_RETURN(::litert::Event event, buffer.GetEvent());
  LITERT_RETURN_IF_ERROR(event.Wait(/*timeout_in_ms=*/-1));
  return absl::OkStatus();
}

struct MetalTensorBufferCopyRegistrar {
  MetalTensorBufferCopyRegistrar() {
    RegisterDeviceTensorBufferRegionCopyFn(DeviceTensorBufferCopyBackend::kMetal,
                                           &CopyMetalTensorBufferRegions);
  }
};

const MetalTensorBufferCopyRegistrar kMetalTensorBufferCopyRegistrar{};

}  // namespace

absl::StatusOr<bool> CopyMetalTensorBufferRegions(const ::litert::Environment& env,
                                                  absl::Span<const TensorBufferRegionCopy> copies) {
  if (copies.empty()) {
    return true;
  }

  auto env_options = env.GetOptions();
  if (!env_options) {
    return false;
  }
  auto queue_option = env_options->GetOption(::litert::EnvironmentOptions::Tag::kMetalCommandQueue);
  if (!queue_option) {
    return false;
  }
  void* raw_queue = ExtractPointerFromVariant(*queue_option);
  if (raw_queue == nullptr) {
    return false;
  }

  @autoreleasepool {
    id<NSObject> queue_obj = (__bridge id<NSObject>)raw_queue;
    if (![queue_obj conformsToProtocol:@protocol(MTLCommandQueue)]) {
      return false;
    }
    id<MTLCommandQueue> queue = (id<MTLCommandQueue>)queue_obj;

    struct MtlCopy {
      id<MTLBuffer> src;
      NSUInteger src_offset;
      id<MTLBuffer> dst;
      NSUInteger dst_offset;
      NSUInteger size;
    };
    std::vector<MtlCopy> mtl_copies;
    mtl_copies.reserve(copies.size());
    for (const auto& copy : copies) {
      if (copy.src == nullptr || copy.dst == nullptr) {
        return absl::InvalidArgumentError("Null region copy buffer.");
      }
      LITERT_ASSIGN_OR_RETURN(const ::litert::TensorBufferType src_type, copy.src->BufferType());
      LITERT_ASSIGN_OR_RETURN(const ::litert::TensorBufferType dst_type, copy.dst->BufferType());
      if (!IsMetalBufferType(src_type) || !IsMetalBufferType(dst_type)) {
        return false;
      }
      if (src_type != dst_type) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Metal region copy requires matching buffer types: src=", static_cast<int>(src_type),
            " vs dst=", static_cast<int>(dst_type), "."));
      }
      LITERT_ASSIGN_OR_RETURN(const size_t src_base_offset, copy.src->Offset());
      LITERT_ASSIGN_OR_RETURN(const size_t dst_base_offset, copy.dst->Offset());
      if (src_base_offset != 0 || dst_base_offset != 0) {
        return false;
      }
      LITERT_ASSIGN_OR_RETURN(const size_t src_size, copy.src->Size());
      LITERT_ASSIGN_OR_RETURN(const size_t dst_size, copy.dst->Size());
      id<MTLBuffer> src = AsMtlBuffer(*copy.src);
      id<MTLBuffer> dst = AsMtlBuffer(*copy.dst);
      if (src == nil || dst == nil) {
        return false;
      }
      if (src.device != queue.device || dst.device != queue.device) {
        return false;
      }
      const size_t src_bound = std::min(src_size, static_cast<size_t>(src.length));
      const size_t dst_bound = std::min(dst_size, static_cast<size_t>(dst.length));
      if (copy.size > src_bound || copy.src_offset > src_bound - copy.size ||
          copy.size > dst_bound || copy.dst_offset > dst_bound - copy.size) {
        return absl::OutOfRangeError(absl::StrCat(
            "Metal region copy out of range: src ", copy.src_offset, "+", copy.size, "/", src_bound,
            ", dst ", copy.dst_offset, "+", copy.size, "/", dst_bound));
      }
      if (copy.size == 0 || (src == dst && copy.src_offset == copy.dst_offset)) {
        continue;
      }
      // `MTLBlitCommandEncoder copyFromBuffer:toBuffer:` is undefined for
      // overlapping ranges within the same `MTLBuffer`; fall back to host-lock
      // `std::memmove`.
      if (src == dst && copy.src_offset < copy.dst_offset + copy.size &&
          copy.dst_offset < copy.src_offset + copy.size) {
        return false;
      }
      mtl_copies.push_back(MtlCopy{src, static_cast<NSUInteger>(copy.src_offset), dst,
                                   static_cast<NSUInteger>(copy.dst_offset),
                                   static_cast<NSUInteger>(copy.size)});
    }

    if (mtl_copies.empty()) {
      return true;
    }

    // Order after GPU work that produced the sources or still reads the
    // destinations (another command queue may have produced them).
    for (const auto& copy : copies) {
      ABSL_RETURN_IF_ERROR(WaitTensorBufferEventIfPresent(*copy.src));
      ABSL_RETURN_IF_ERROR(WaitTensorBufferEventIfPresent(*copy.dst));
    }

    id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
    if (command_buffer == nil) {
      return absl::InternalError("Failed to create Metal command buffer.");
    }
    id<MTLBlitCommandEncoder> blit = [command_buffer blitCommandEncoder];
    if (blit == nil) {
      return absl::InternalError("Failed to create Metal blit command encoder.");
    }
    for (const auto& c : mtl_copies) {
      [blit copyFromBuffer:c.src
               sourceOffset:c.src_offset
                   toBuffer:c.dst
          destinationOffset:c.dst_offset
                       size:c.size];
#if TARGET_OS_OSX
      if (c.dst.storageMode == MTLStorageModeManaged) {
        [blit synchronizeResource:c.dst];
      }
#endif
    }
    [blit endEncoding];
    [command_buffer commit];
    [command_buffer waitUntilCompleted];
    if (command_buffer.status != MTLCommandBufferStatusCompleted) {
      NSString* desc = command_buffer.error.localizedDescription;
      const char* desc_cstr = desc != nil ? desc.UTF8String : nullptr;
      return absl::InternalError(absl::StrCat(
          "Metal blit command buffer failed with status ", static_cast<int>(command_buffer.status),
          desc_cstr != nil ? absl::StrCat(": ", desc_cstr) : ""));
    }
    return true;
  }
}

}  // namespace litert::lm
