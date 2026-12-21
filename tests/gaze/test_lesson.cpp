// Native test of gaze_ray.h's head_relative and LessonWriter round trip (path given by GAZEPINCH_LESSON_TEST).
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include "gaze_ray.h"

struct Q { float w, x, y, z; };
static Q mul(Q a, Q b) {
    return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
static Q from_ray(float yaw, float pitch) {
    gazepinch::Ray r;
    r.yaw = yaw, r.pitch = pitch;
    float q[4];
    gazepinch::RayReader::rotation(r, q);
    return {q[0], q[1], q[2], q[3]};
}
int main() {
    int bad = 0;
    const Q head = from_ray(30, -10);  // head turned 30 left, 10 down
    for (float y : {-25.f, 0.f, 12.f}) for (float p : {-15.f, 0.f, 8.f}) {
        float oy, op;
        gazepinch::head_relative(head, mul(head, from_ray(y, p)), oy, op);
        if (std::fabs(oy - y) > 0.01f || std::fabs(op - p) > 0.01f) { std::printf("bad %f %f -> %f %f\n", y, p, oy, op); ++bad; }
    }
    gazepinch::LessonWriter lw;
    if (!lw.send(head, mul(head, from_ray(5, 2)), mul(head, from_ray(7, 1)))) { std::printf("nowrite\n"); return 3; }
    std::printf("%s\n", bad ? "FAIL" : "ok");
    return bad ? 1 : 0;
}
