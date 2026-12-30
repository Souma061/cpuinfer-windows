#include "cpuinfer/tokenizer.hpp"

#include "llama.h"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace cpuinfer {
namespace {
std::int32_t CheckedSize(std::size_t size) {
  if (size >
      static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    throw std::length_error("Input exceeds the tokenizer limits");
  }
  return static_cast<std::int32_t>(size);
}
} // namespace
void Tokenizer::FreeModel::operator()(llama_model *model) const noexcept {
  llama_model_free(model);
}
Tokenizer::Tokenizer(const std::string &model_path) {
  auto params = llama_model_default_params();
  params.vocab_only = true;

  model_.reset(llama_model_load_from_file(model_path.c_str(), params));
  if (!model_) {
    throw std::runtime_error("Failed to load tokenizer from " + model_path);
  }
}
std::vector<std::int32_t> Tokenizer::Encode(std::string_view text) const {
  if (text.empty()) {
    return {};
  }
  const auto *vocab = llama_model_get_vocab(model_.get());
  const auto text_size = CheckedSize(text.size());

  std::vector<std::int32_t> tokens(32);
  auto count = llama_tokenize(vocab, text.data(), text_size, tokens.data(),
                              CheckedSize(tokens.size()), /*add_special=*/false,
                              /*parse_special=*/false);
  if (count == std::numeric_limits<std::int32_t>::min()) {
    throw std::length_error("Token count exceeds the tokenizer size limits");
  }
  if (count < 0) {
    tokens.resize(static_cast<std::size_t>(-count));
    count = llama_tokenize(vocab, text.data(), text_size, tokens.data(),
                           CheckedSize(tokens.size()), /*add_special=*/false,
                           /*parse_special=*/false);
    if (count < 0) {
      throw std::runtime_error("Failed to tokenize");
    }
  }
  tokens.resize(static_cast<std::size_t>(count));
  return tokens;
}
std::string Tokenizer::Decode(std::span<const std::int32_t> tokens) const {
  if (tokens.empty()) {
    return {};
  }
  const auto *vocab = llama_model_get_vocab(model_.get());
  const auto token_count = CheckedSize(tokens.size());
  const auto vocab_size = llama_vocab_n_tokens(vocab);

  for (const auto id : tokens) {
    if (id < 0 || id >= vocab_size) {
      throw std::out_of_range("Token ID is outside the tokenizer vocab");
    }
  }
  std::string text(128, '\0');
  auto count =
      llama_detokenize(vocab, tokens.data(), token_count, text.data(),
                       CheckedSize(text.size()),
                       /*remove_special=*/true, /*unparse_special=*/false);

  if (count == std::numeric_limits<std::int32_t>::min()) {
    throw std::length_error("Decoded text exceeds the tokenizer size limit");
  }
  if (count < 0) {
    text.resize(static_cast<std::size_t>(-count));
    count =
        llama_detokenize(vocab, tokens.data(), token_count, text.data(),
                         CheckedSize(text.size()),
                         /*remove_special=*/true, /*unparse_special=*/false);
  }
  if (count < 0) {
    throw std::runtime_error("Failed to decode tokens");
  }

  text.resize(static_cast<std::size_t>(count));
  return text;
}
} // namespace cpuinfer
