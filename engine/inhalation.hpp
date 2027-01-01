#pragma once
#include <algorithm>

#ifndef VOX_INHALE_LIMIT
#define VOX_INHALE_LIMIT 0.20
#endif

namespace vox {
// Additional fraction of the *existing* irreversible quadratic drop.
// VOX_INHALE_LIMIT is a total cap, never a second source of power.
inline double inhalation_extra_w(double drive_pa, double respiratory_flow,
                                  double quadratic_w, double base_fraction) {
    static_assert(VOX_INHALE_LIMIT >= 0. && VOX_INHALE_LIMIT <= 1.);
    if (drive_pa >= 0. || respiratory_flow >= 0. || quadratic_w <= 0.) return 0.;
    // Same opening schedule as the inspiratory aperture in the fold model.
    const double z = std::min(1., -drive_pa / 136.);
    const double open = z * z * (3. - 2. * z);
    return open * std::max(0., VOX_INHALE_LIMIT - base_fraction) * quadratic_w;
}
} // namespace vox
