#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>


struct llama_model;


namespace cpuinfer {
class Tokenizer {
public:
  explicit Tokenizer(const std::string &model_path);

  std::vector<std::int32_t> Encode(std::string_view text) const;
  std::string Decode(std::span<const std::int32_t> tokens) const;

private:
  struct FreeModel {
    void operator()(llama_model *model) const noexcept;
  };
  std::unique_ptr<llama_model,FreeModel> model_;
    };
} // namespace cpuinfer
