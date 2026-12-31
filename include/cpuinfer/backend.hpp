#pragma once
#include "cpuinfer/gguf.hpp"
#include <span>
#include <vector>

namespace cpuinfer {
std::vector<float> RmsNorm(std::span<const float> Input,
                           std::span<const float> weights, float epsilon);
std::vector<float> MatVecF32(const GgufTensorInfo &matrix,
                             std::span<const float> input);
} // namespace cpuinfer
