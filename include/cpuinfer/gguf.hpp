#pragma once

#include "./mmapped_bytes.hpp"


#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

struct gguf_context;

namespace cpuinfer {
struct GgufHeader {
  std::uint32_t version;
  std::uint64_t tensor_count;
  std::uint64_t metadata_count;
};
GgufHeader ReadGgufHeader(std::span<const std::uint8_t> bytes);
enum class GgmlType : uint32_t {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q8_0 = 8,
  Q4_K = 12,
  Q6_K = 14,

};

const char *GgmlTypeName(GgmlType type);
struct GgufTensorInfo {
  std::array<int64_t, 4> dimensions;
  GgmlType type;
  const void *data;
  size_t nbytes;
};
class GgufFile {
public:
  static GgufFile
  LoadFromFile(const std::filesystem::path &path); // Load a GGUF file from disk
  std::string GetString(const std::string &key,
                        const std::string &fallback =
                            "") const; // Get a string value from the GGUF file
  uint64_t GetUnsigned(const std::string &key, uint64_t fallback = 0)
      const; // Get an unsigned integer value from the GGUF file
  float
  GetFloat(const std::string &key,
           float fallback = 0.0f) const; // Get a float value from the GGUF file
  std::optional<GgufTensorInfo> FindTensor(
      const std::string &name) const; // Find a tensor by name in the GGUF file
  GgufTensorInfo RequireTensor(const std::string &name)
      const; // Require a tensor by name in the GGUF file (throws if not found)
private:
  struct FreeMetadata {
    void operator()(gguf_context *ctx) const noexcept;
  };
  GgufFile() =
      default; // Private constructor to enforce loading through LoadFromFile
  std::string path_;
  MappedFile mapped_file_;
  std::unique_ptr<gguf_context, FreeMetadata> ctx_;
};
} // namespace cpuinfer
