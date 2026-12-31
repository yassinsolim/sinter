// src/models/ernie55/tokenizer/pretok_ernie55.cpp - ERNIE 5.5 pre-tokenizer matching tokenizer.json:
//   1. Isolate runs of numbers, then the decimal digits in them (\p{Nd}+), each run in right-aligned groups of 3
//      (e.g. "12345" -> "12", "345"; "1000²" -> "1", "000", "²").
//   2. Isolate CJK/kana runs: [\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+
//   3. Split every piece left, the CJK/kana runs too, with:
//      [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
#include "models/ernie55/adapter.hpp"

#include "unicode_flags.hpp"

namespace basalt::models::ernie55 {

void pretok_ernie55(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cjk_words(text, size, ends, program::tokenizer::CjkWordMode::Right3Resplit);
}

}  // namespace basalt::models::ernie55
