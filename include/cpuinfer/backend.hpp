#pragma once

#include <span>
#include <vector>

namespace cpuinfer {
std::vector<float> RmsNorm(std::span<const float> Input,
                           std::span<const float> weights, float epsilon);
} // namespace cpuinfer
