#pragma once

#include "llt_layout.h"
#include <vector>

namespace llt {
struct Schedule {
    std::vector<uint32_t> jobs;
    std::vector<uint32_t> ranges;
};

Schedule BuildSchedule(int stripes, int cores);
}  // namespace llt
