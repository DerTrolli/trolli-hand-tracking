// Native test: gaze_ray.h reads what gazed.py writes, and its rotation points -Z along the gaze.
// Run by test_gaze.py (needs g++). argv[1] = ray file path (a copy, since kPath is fixed for the driver).
#include <cassert>
#include <cmath>
#include <cstdio>
#include "gaze_ray.h"

int main() {
    gazepinch::Ray r;
    gazepinch::RayReader rd;
    if (!rd.latest(r, 1.0)) { std::printf("noray\n"); return 2; }
    float q[4];
    gazepinch::RayReader::rotation(r, q);
    // rotate (0,0,-1) by q
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    const float vx = 0, vy = 0, vz = -1;
    // v' = v + 2w(u x v) + 2 u x (u x v), u = (x,y,z)
    float cx = y * vz - z * vy, cy = z * vx - x * vz, cz = x * vy - y * vx;
    float ccx = y * cz - z * cy, ccy = z * cx - x * cz, ccz = x * cy - y * cx;
    float ox = vx + 2 * (w * cx + ccx), oy = vy + 2 * (w * cy + ccy), oz = vz + 2 * (w * cz + ccz);
    float yaw = std::atan2(-ox, -oz) * 180 / M_PI, pitch = std::atan2(oy, std::hypot(ox, oz)) * 180 / M_PI;
    std::printf("%.3f %.3f %.3f %.3f %u\n", r.yaw, r.pitch, yaw, pitch, r.flags);
    return 0;
}
