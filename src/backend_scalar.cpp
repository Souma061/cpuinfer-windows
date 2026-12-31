#include "cpuinfer/backend.hpp"
#include "cpuinfer/gguf.hpp"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>
#include <wincontypes.h>

namespace cpuinfer {
std::vector<float> RmsNorm(std::span<const float> input,
                           std::span<const float> weights, float epsilon) {
  if (input.empty() || input.size() != weights.size()) {
    throw std::invalid_argument(
        "RMSNorm requires equally sized,nonempty input and weights");
  }
  if (!std::isfinite(epsilon) || epsilon <= 0.0f) {
    throw std::invalid_argument("RMSNorm epsilon must be finite and positive");
  }
  // accumulate in double to reduce rounding error
  double sum_squares = 0.0;
  for (const float value : input) {
    sum_squares += static_cast<double>(value) * value;
  }
  const double mean_square = sum_squares / static_cast<double>(input.size());
  const double scale = 1.0 / std::sqrt(mean_square + epsilon);
  std::vector<float> output(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    output[i] = static_cast<float>(input[i] * scale * weights[i]);
  }
  return output;
}
std::vector<float> MatVecF32(const GgufTensorInfo &matrix,
                             std::span<const float> input) {
  if (matrix.type != GgmlType::F32 || matrix.dimensions[0] <= 0 ||
      matrix.dimensions[1] <= 0 || matrix.dimensions[2] != 1 ||
      matrix.dimensions[3] != 1 || matrix.data == nullptr) {
    throw std::invalid_argument("MatVec32 requires a 2D F32 matrix");
  }
  const auto cols = static_cast<std::size_t>(matrix.dimensions[0]);
  const auto rows = static_cast<std::size_t>(matrix.dimensions[1]);

  if (input.size() != cols) {
    throw std::invalid_argument("Matrix input width does not match vector");
  }
  // division checks the availble storage without overfloawing a product
  if (rows > matrix.nbytes / sizeof(float) / cols) {
    throw std::invalid_argument("Matrix exceeds its avilable weiht bytes");
  }
  const auto *bytes = static_cast<const unsigned char *>(matrix.data);
  std::vector<float> output(rows);

  for (std::size_t row = 0; row < rows; ++row) {
    double sum = 0.0;

    for (std::size_t col = 0; col < cols; ++col) {
      const auto index = row * cols + col;

      float weight;
      std::memcpy(&weight, bytes + index * sizeof(float), sizeof(float));
      sum += static_cast<double>(weight) * input[col];
    }
    output[row] = static_cast<float>(sum);
  }
  return output;
}
} // namespace cpuinfer
