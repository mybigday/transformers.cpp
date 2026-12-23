#pragma once

#include "transformers/models.h"

namespace transformers {

// The box of a detection model, which has the center, the width and the height
inline Box corners(const float * box) {
    return { box[0] - box[2] * 0.5f, box[1] - box[3] * 0.5f, box[0] + box[2] * 0.5f, box[1] + box[3] * 0.5f };
}

} // namespace transformers
