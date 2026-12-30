#include "cpuinfer/model.hpp"

#include <cstring>
#include <stdexcept>

namespace cpuinfer {

std::vector<float> ReadTokenEmbedding(const GgufTensorInfo &tensor,
                                      std::size_t token_id) {
  if (tensor.type != GgmlType::F32 || tensor.data == nullptr ||
      tensor.dimensions[0] <= 0 || tensor.dimensions[1] <= 0 ||
      tensor.dimensions[2] != 1 || tensor.dimensions[3] != 1) {
    throw std::runtime_error("Expected a 2D F32 embedding tensor");
  }

  const auto width = static_cast<std::size_t>(tensor.dimensions[0]);
  const auto rows = static_cast<std::size_t>(tensor.dimensions[1]);

  if (token_id >= rows) {
    throw std::out_of_range("Token ID exceeds the embedding table");
  }
  if (width > tensor.nbytes / sizeof(float)) {
    throw std::runtime_error("Embedding row exceeds tensor data");
  }

  const auto row_bytes = width * sizeof(float);
  if (token_id >= tensor.nbytes / row_bytes) {
    throw std::runtime_error("Embedding row exceeds tensor data");
  }

  const auto *bytes = static_cast<const unsigned char *>(tensor.data);
  std::vector<float> embedding(width);
  std::memcpy(embedding.data(), bytes + token_id * row_bytes, row_bytes);
  return embedding;
}

} // namespace cpuinfer
