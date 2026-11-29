// MIT License
//
// Copyright (c) 2025 Jacopo Cioni.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// TASK.md Task 94: prints the odometry parameter table (cio_lio_core/lio_config_fields.hpp) for the documentation, so
// that README.md and docs/pages/config.rst are generated from the one table and never copied by hand
// (scripts/update_parameter_docs.py).
//
//   cio_lio_parameters markdown|rst

#include "cio_lio_core/lio_config_fields.hpp"

#include <iostream>
#include <sstream>
#include <string>
#include <type_traits>

namespace {

template <typename T>
std::string valueText(const T& value) {
  if constexpr (std::is_same_v<T, bool>) {
    return value ? "true" : "false";
  } else {
    std::ostringstream text;
    text << value;
    return text.str();
  }
}

template <typename Field>
std::string rangeText(const Field& field) {
  using Value = std::remove_cvref_t<decltype(field.min)>;
  if constexpr (std::is_same_v<Value, bool>) {
    return "true / false";
  } else {
    return "[" + valueText(field.min) + ", " + valueText(field.max) + "]";
  }
}

} // namespace

int main(int argc, char** argv) {
  const std::string format = argc > 1 ? argv[1] : "markdown";
  if (format != "markdown" && format != "rst") {
    std::cerr << "usage: cio_lio_parameters markdown|rst\n";
    return 1;
  }
  const cio_lio::core::LIO::Config defaults;
  if (format == "markdown") {
    std::cout << "| Parameter | Level | Default | Range | Description |\n|---|---|---|---|---|\n";
  } else {
    std::cout << ".. list-table::\n   :header-rows: 1\n   :widths: 22 10 10 14 44\n\n"
              << "   * - Parameter\n     - Level\n     - Default\n     - Range\n     - Description\n";
  }
  cio_lio::core::visitConfigFields([&](const auto& field) {
    const std::string name(field.name);
    const std::string level(cio_lio::core::toString(field.level));
    const std::string value = valueText(defaults.*field.member);
    const std::string range = rangeText(field);
    const std::string description(field.description);
    if (format == "markdown") {
      std::cout << "| `" << name << "` | " << level << " | " << value << " | " << range << " | " << description
                << " |\n";
    } else {
      std::cout << "   * - ``" << name << "``\n     - " << level << "\n     - " << value << "\n     - " << range
                << "\n     - " << description << "\n";
    }
  });
  return 0;
}
