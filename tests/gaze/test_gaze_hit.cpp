// Native test for gaze_hit.h: writer -> reader round trip, freshness, and where the beam starts.
#include "gaze_hit.h"

#include <cstdio>
#include <unistd.h>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %d %s\n", __LINE__, #c); ++fails; } } while (0)

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    gazepinch::HitReader r(argv[1]);
    float d = -1;
    CHECK(!r.distance(d));  // no file yet
    gazepinch::HitWriter w;
    CHECK(w.open(argv[1]));
    w.write(true, 1.25f);
    sleep(1);  // the reader looks for a missing file at most once a second
    w.write(true, 1.25f);
    CHECK(r.distance(d) && d > 1.24f && d < 1.26f);
    w.write(false, 0);
    CHECK(!r.distance(d));
    w.write(true, 2.0f, gazepinch::now_raw() - 1.0);  // stale
    CHECK(!r.distance(d));
    // Beam start: 90% of 1.5 m; never closer than the normal start; at least 3 cm before the panel.
    CHECK(std::fabs(gazepinch::beam_start(0.5f, true, 1.5f, 0.9f) - 1.35f) < 1e-4f);
    CHECK(gazepinch::beam_start(0.5f, true, 0.4f, 0.9f) == 0.5f);
    CHECK(std::fabs(gazepinch::beam_start(0.1f, true, 0.2f, 0.98f) - 0.17f) < 1e-4f);
    CHECK(gazepinch::beam_start(0.5f, false, 2.0f, 0.9f) == 0.5f);
    CHECK(gazepinch::beam_start(0.5f, true, 2.0f, 0.0f) == 0.5f);
    std::printf(fails ? "%d failures\n" : "gaze_hit ok\n", fails);
    return fails ? 1 : 0;
}
