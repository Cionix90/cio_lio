// Copyright (c) 2026 Jacopo Cioni.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed
// on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for
// the specific language governing permissions and limitations under the License.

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
