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

// TASK.md Task 94: prints the odometry parameter table (cio_lio_core/lio_config_fields.hpp) as Markdown for the
// documentation, so that README.md and docs/pages/config.md are generated from the one table and never copied by
// hand (scripts/update_parameter_docs.py).
//
//   cio_lio_parameters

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

int main() {
  const cio_lio::core::LIO::Config defaults;
  std::cout << "| Parameter | Level | Default | Range | Description |\n|---|---|---|---|---|\n";
  cio_lio::core::visitConfigFields([&](const auto& field) {
    std::cout << "| `" << field.name << "` | " << cio_lio::core::toString(field.level) << " | "
              << valueText(defaults.*field.member) << " | " << rangeText(field) << " | " << field.description
              << " |\n";
  });
  return 0;
}
