#include "cpuinfer/backend.hpp"

#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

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
} // namespace cpuinfer
