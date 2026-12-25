#pragma once

#include <string>
#include <vector>

namespace extensa::setup {

// On success a nonempty serve_argv transfers control to the normal serve parser.
int prepare_up(int argc, char** argv, unsigned (*vram_mib)(), unsigned ram_mib,
               std::vector<std::string>& serve_argv);

}  // namespace extensa::setup
