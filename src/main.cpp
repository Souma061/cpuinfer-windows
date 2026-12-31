#include "cpuinfer/gguf.hpp"
#include "cpuinfer/tokenizer.hpp"
// #include "cpuinfer/mmapped_bytes.hpp"
#include "cpuinfer/backend.hpp"
#include "cpuinfer/model.hpp"

#define WIN32_LEAN_AND_MEAN
#include <Windows.h>
// #include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
// #include <iterator>
// #include <stdexcept>
#include <string>
#include <vector>

// #include <winnt.h>

namespace {

std::string ToUtf8(const wchar_t *text) {
  const int size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text, -1,
                                       nullptr, 0, nullptr, nullptr);
  if (size == 0) {
    throw std::runtime_error(
        "Failed to convert command-line argument to UTF-8");
  }

  std::string result(size, '\0');
  if (WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text, -1,
                          result.data(), size, nullptr, nullptr) == 0) {
    throw std::runtime_error(
        "Failed to convert command-line argument to UTF-8");
  }
  result.pop_back(); // Remove the converted null terminator.
  return result;
}

} // namespace

int wmain(int argc, wchar_t *argv[]) {
  SetConsoleOutputCP(CP_UTF8);
  if (argc != 3) {
    std::cerr << "Usage: cpuinfer <model.gguf> \"prompt\"\n";
    return 1;
  }

  try {
    const std::string model_path = ToUtf8(argv[1]);
    const std::string prompt = ToUtf8(argv[2]);
    const auto file =
        cpuinfer::GgufFile::LoadFromFile(std::filesystem::path(argv[1]));

    const auto architecture = file.GetString("general.architecture", "unknown");
    std::cout << "Architecture: " << architecture << '\n'
              << "Context length: "
              << file.GetUnsigned(architecture + ".context_length") << '\n';
    std::cout << "RMS norm epsilon: "
              << file.GetFloat(
                     architecture + ".attention.layer_norm_rms_epsilon", -1.0f)
              << '\n';
    const auto tensor = file.RequireTensor("token_embd.weight");
    std::cout << "Embedding dimensions";
    for (const auto dimensions : tensor.dimensions) {
      std::cout << ' ' << dimensions;
    }
    std::cout << "\nEmbedding type ID: "
              << static_cast<std::uint32_t>(tensor.type) << "\nEmbedding bytes "
              << tensor.nbytes << '\n';

    const cpuinfer::Tokenizer tokenizer(model_path);
    const auto tokens = tokenizer.Encode(prompt);

    std::cout << "Decoded: " << tokenizer.Decode(tokens) << '\n';
    const auto norm_tensor = file.RequireTensor("blk.0.attn_norm.weight");

    if (norm_tensor.type != cpuinfer::GgmlType::F32 ||
        norm_tensor.data == nullptr ||
        norm_tensor.dimensions[0] != tensor.dimensions[0] ||
        norm_tensor.dimensions[0] <= 0 || norm_tensor.dimensions[1] != 1 ||
        norm_tensor.dimensions[2] != 1 || norm_tensor.dimensions[3] != 1) {
      throw std::runtime_error("Invalid layer 0 normalization weights");
    }

    std::vector<float> norm_weights(
        static_cast<std::size_t>(norm_tensor.dimensions[0]));

    const auto weight_bytes = norm_weights.size() * sizeof(float);
    if (norm_tensor.nbytes != weight_bytes) {
      throw std::runtime_error("Invalid normalization weight byte count");
    }

    std::memcpy(norm_weights.data(), norm_tensor.data, weight_bytes);

    const float epsilon = file.GetFloat(
        architecture + ".attention.layer_norm_rms_epsilon", -1.0f);
    const auto q_weight = file.RequireTensor("blk.0.attn_q.weight");
    const auto k_weight = file.RequireTensor("blk.0.attn_k.weight");
    const auto v_weight = file.RequireTensor("blk.0.attn_v.weight");

    for (const auto id : tokens) {
      const auto embedding =
          cpuinfer::ReadTokenEmbedding(tensor, static_cast<std::size_t>(id));
      const auto normalized =
          cpuinfer::RmsNorm(embedding, norm_weights, epsilon);

      std::cout << "First normalized values:";
      for (std::size_t i = 0; i < normalized.size() && i < 4; ++i) {
        std::cout << ' ' << normalized[i];
      }
      std::cout << '\n';
      const auto query = cpuinfer::MatVecF32(q_weight, normalized);
      const auto key = cpuinfer::MatVecF32(k_weight, normalized);
      const auto value = cpuinfer::MatVecF32(v_weight, normalized);

      std::cout << "Token " << id << " Q size: " << query.size()
                << " K size: " << key.size() << " V size: " << value.size()
                << '\n';

      std::cout << "First Q values:";
      for (std::size_t i = 0; i < query.size() && i < 4; ++i) {
        std::cout << ' ' << query[i];
      }
      std::cout << '\n';

      std::cout << "Token " << id << " has " << embedding.size()
                << " embedding values\n";
    }

  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
