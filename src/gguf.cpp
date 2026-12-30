#include "cpuinfer/gguf.hpp"

#include "gguf.h"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

namespace cpuinfer {
namespace {
template <typename UInt>
UInt ReadLittleEndian(std::span<const std::uint8_t> bytes, std::size_t offset) {
  UInt value = 0;
  for (std::size_t i = 0; i < sizeof(UInt); ++i) {
    value |= static_cast<UInt>(bytes[offset + i]) << (8 * i);
  }
  return value;
}
} // namespace
GgufHeader ReadGgufHeader(std::span<const std::uint8_t> bytes) {
  constexpr std::size_t header_size = 24;
  if (bytes.size() < header_size) {
    throw std::runtime_error(
        "GGUF file is too small to contain a valid header");
  }
  if (std::memcmp(bytes.data(), "GGUF", 4) != 0) {
    throw std::runtime_error(
        "GGUF file does not start with the magic number 'GGUF'");
  }
  const auto version = ReadLittleEndian<std::uint32_t>(bytes, 4);
  if (version != 3) {
    throw std::runtime_error("Unsupported GGUF version: " +
                             std::to_string(version));
  }
  const auto tensor_count = ReadLittleEndian<std::uint64_t>(bytes, 8);
  const auto metadata_count = ReadLittleEndian<std::uint64_t>(bytes, 16);
  return GgufHeader{version, tensor_count, metadata_count};

} // namespace

void GgufFile::FreeMetadata::operator()(gguf_context *ctx) const noexcept {
  gguf_free(ctx);
}
GgufFile GgufFile::LoadFromFile(const std::filesystem::path &path) {
  GgufFile file;
  file.mapped_file_ = map_file(path);
  const auto *bytes = file.mapped_file_.bytes.get();
  const auto size = file.mapped_file_.size;
  ReadGgufHeader({bytes, size});
  const gguf_init_params params{
      .no_alloc = true,
      .ctx = nullptr,
  };
  file.ctx_.reset(gguf_init_from_buffer(bytes, size, params));
  if (!file.ctx_) {
    throw std::runtime_error("Failed to initialize GGUF context");
  }
  return file;
}
std::string GgufFile::GetString(const std::string &key,
                                const std::string &fallback) const {
  const auto *ctx = ctx_.get();
  const auto id = gguf_find_key(ctx, key.c_str());
  if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_STRING) {
    return fallback;
  }
  return gguf_get_val_str(ctx, id);
}
float GgufFile::GetFloat(const std::string &key, float fallback) const {
  const auto *ctx = ctx_.get();
  const auto id = gguf_find_key(ctx, key.c_str());
  if (id < 0) {
    return fallback;
  }
  switch (gguf_get_kv_type(ctx, id)) {
  case GGUF_TYPE_FLOAT32:
    return gguf_get_val_f32(ctx, id);
  case GGUF_TYPE_FLOAT64: {
    const double value = gguf_get_val_f64(ctx, id);
    constexpr double max_float = std::numeric_limits<float>::max();
    if (!(value >= -max_float && value <= max_float)) {
      return fallback;
    }
    return static_cast<float>(value);
  }
  case GGUF_TYPE_UINT8:
    return static_cast<float>(gguf_get_val_u8(ctx, id));
  case GGUF_TYPE_UINT16:
    return static_cast<float>(gguf_get_val_u16(ctx, id));
  case GGUF_TYPE_UINT32:
    return static_cast<float>(gguf_get_val_u32(ctx, id));
  case GGUF_TYPE_UINT64:
    return static_cast<float>(gguf_get_val_u64(ctx, id));
  case GGUF_TYPE_INT8:
    return static_cast<float>(gguf_get_val_i8(ctx, id));
  case GGUF_TYPE_INT16:
    return static_cast<float>(gguf_get_val_i16(ctx, id));
  case GGUF_TYPE_INT32:
    return static_cast<float>(gguf_get_val_i32(ctx, id));
  case GGUF_TYPE_INT64:
    return static_cast<float>(gguf_get_val_i64(ctx, id));

  default:
    return fallback;
  }
}
std::uint64_t GgufFile::GetUnsigned(const std::string &key,
                                    uint64_t fallback) const {
  const auto *ctx = ctx_.get();
  const auto id = gguf_find_key(ctx, key.c_str());
  if (id < 0) {
    return fallback;
  }
  const auto from_signed = [fallback](std::int64_t value) -> std::uint64_t {
    return value >= 0 ? static_cast<std::uint64_t>(value) : fallback;
  };
  switch (gguf_get_kv_type(ctx, id)) {
  case GGUF_TYPE_UINT8:
    return gguf_get_val_u8(ctx, id);
  case GGUF_TYPE_UINT16:
    return gguf_get_val_u16(ctx, id);
  case GGUF_TYPE_UINT32:
    return gguf_get_val_u32(ctx, id);
  case GGUF_TYPE_UINT64:
    return gguf_get_val_u64(ctx, id);
  case GGUF_TYPE_INT8:
    return from_signed(gguf_get_val_i8(ctx, id));
  case GGUF_TYPE_INT16:
    return from_signed(gguf_get_val_i16(ctx, id));
  case GGUF_TYPE_INT32:
    return from_signed(gguf_get_val_i32(ctx, id));
  case GGUF_TYPE_INT64:
    return from_signed(gguf_get_val_i64(ctx, id));

  default:
    return fallback;
  }
}
std::optional<GgufTensorInfo>
GgufFile::FindTensor(const std::string &name) const {
  const auto *ctx = ctx_.get();
  const auto id = gguf_find_tensor(ctx, name.c_str());

  if (id < 0) {
    return std::nullopt;
  }
  const auto data_offset = gguf_get_data_offset(ctx);
  const auto tensor_offset = gguf_get_tensor_offset(ctx, id);
  const auto nbytes = gguf_get_tensor_size(ctx, id);
  const auto file_size = mapped_file_.size;

  if (data_offset > file_size || tensor_offset > file_size - data_offset ||
      nbytes > file_size - data_offset - tensor_offset) {
    throw std::runtime_error("Tensor extends past the mapped_file_" + name);
  }
  const auto *ne = gguf_get_tensor_ne(ctx, id);
  return GgufTensorInfo {
    .dimensions = {ne[0], ne[1], ne[2], ne[3]},
    .type = static_cast<GgmlType>(gguf_get_tensor_type(ctx, id)),
    .data = mapped_file_.bytes.get() + data_offset + tensor_offset,
    .nbytes = nbytes,
  };
}
GgufTensorInfo GgufFile::RequireTensor(const std::string &name) const {
  const auto tensor = FindTensor(name);
  if (!tensor) {
    throw std::runtime_error("Missing GGUF tensor" + name);
  }
  return *tensor;
}
} // namespace cpuinfer
