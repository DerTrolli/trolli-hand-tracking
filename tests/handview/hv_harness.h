// A small offline harness around fht_handview's own drawing code (include after tools/hv_offline.cpp): a software-GPU
// picture slot, hands placed from the generic hand's joints, and what the loop in main() does per hand (the guide test
// and the storyboard share it, so they draw as the viewer does).
#pragma once
#include "tools/hv_offline.cpp"
using namespace fht;
#pragma GCC diagnostic ignored "-Wsubobject-linkage"  // fht_handview.cpp keeps its types in an anonymous namespace

struct Harness {
    Vk vk;
    Renderer rd;
    GpuModel gm;
    Slot sl;
    uint32_t eye = 0;
    VkBuffer rb = VK_NULL_HANDLE;
    void* rp = nullptr;
    PFN_vkCmdCopyImageToBuffer copy_fn = nullptr;

    bool init(uint32_t eye_px, std::string& err) {
        eye = eye_px;
        if (!vk_init(vk, err) || !make_renderer(vk, rd, err)) return false;
        copy_fn = reinterpret_cast<PFN_vkCmdCopyImageToBuffer>(vk.GetDeviceProcAddr(vk.device, "vkCmdCopyImageToBuffer"));
        auto lm = hand_models::from_builtin(hand_models::kModels[hand_models::find("generic")]);
        return upload_model(vk, rd, lm, gm, err) && make_slot(vk, rd, sl, eye, true, err) &&
               make_buffer(vk, rb, rp, eye * 2 * eye * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, err);
    }

    // A hand as the generic model has it (right-handed frame: fingers F, across the knuckles from the index A),
    // wrist at `wrist`; joints only.
    debugview::HandPacket place(int s, Vec3 wrist, Vec3 F, Vec3 A, bool guide) const {
        const Vec3* J = gm.mesh[s].J;
        Vec3 f = normalize(J[12] - J[1], {0, 1, 0}), a0 = J[21] - J[6];
        a0 = normalize(a0 - f * dot(a0, f), {1, 0, 0});
        Vec3 n = cross(f, a0), N = cross(F, A);
        debugview::HandPacket hp;
        hp.valid = 1;
        hp.side = static_cast<uint8_t>(s);
        hp.flags = guide ? 1 : 0;
        for (int j = 0; j < 26; ++j) {
            Vec3 d = J[j] - J[1], p = wrist + F * dot(d, f) + A * dot(d, a0) + N * dot(d, n);
            hp.joints[j][0] = p.x, hp.joints[j][1] = p.y, hp.joints[j][2] = p.z;
        }
        return hp;
    }

    // One picture of `hands` (one or two, one depth buffer) on quad q, as the left or right eye sees it: premultiplied
    // RGBA, eye x eye.
    std::vector<uint8_t> draw(const std::vector<debugview::HandPacket>& hands, const Quad& q, const Vec3 eyes[2],
                              const Settings& st, int which_eye = 0) {
        Draw ds[2];
        int nd = 0;
        std::vector<Inst> inst;  // the guide marks only: no capsule hands here
        for (const auto& h : hands) {
            Draw& d = ds[nd];
            const int s = h.side;
            Vec3 J[26];
            for (int j = 0; j < 26; ++j) J[j] = v3(h.joints[j]);
            float (*bp)[16] = nd == 0 ? sl.bones_p : sl.bones2_p;
            d.bones = nd == 0 ? sl.bones_set : sl.bones2_set;
            ++nd;
            hand_skin::bone_matrices(hand_skin::bones(gm.mesh[s], J, st.palm_mm * 0.001f, st.finger_width), bp);
            hand_look(d, &gm, s, is_guide(h), st, st.look == "ghost", is_guide_ok(h));
            d.guide = is_guide(h);
            if (d.guide) guide_marks(inst, h, st.guide_color[s], gm.mesh[s], is_guide_ok(h) ? st.guide_ok : nullptr);  // as main() does
        }
        ds[0].pre = 0;
        ds[0].under = ds[0].count = static_cast<uint32_t>(inst.size());
        std::memcpy(sl.inst_p, inst.data(), inst.size() * sizeof(Inst));
        std::array<float, 16> vp[2] = {eye_matrix(q, eyes[0]), eye_matrix(q, eyes[1])};
        vk.WaitForFences(vk.device, 1, &sl.fence, VK_TRUE, UINT64_MAX);
        render(vk, rd, sl, vp, eyes, ds, nd);
        vk.WaitForFences(vk.device, 1, &sl.fence, VK_TRUE, UINT64_MAX);
        VkCommandBuffer cb = sl.cmd;
        vk.ResetCommandBuffer(cb, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vk.BeginCommandBuffer(cb, &bi);
        VkBufferImageCopy c{};
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {eye * 2, eye, 1};
        copy_fn(cb, sl.image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &c);
        vk.EndCommandBuffer(cb);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        vk.ResetFences(vk.device, 1, &sl.fence);
        vk.QueueSubmit(vk.queue, 1, &si, sl.fence);
        vk.WaitForFences(vk.device, 1, &sl.fence, VK_TRUE, UINT64_MAX);
        std::vector<uint8_t> img(eye * eye * 4);
        const uint8_t* src = static_cast<const uint8_t*>(rp) + which_eye * eye * 4;
        for (uint32_t y = 0; y < eye; ++y) std::memcpy(&img[y * eye * 4], src + y * eye * 2 * 4, eye * 4);
        return img;
    }
};

// A quad facing `mid`, upright, centered at c.
inline Quad quad_facing(Vec3 c, Vec3 mid, float width) {
    Quad q;
    q.c = c;
    q.z = normalize(mid - c, {0, 0, 1});
    Vec3 up{0, 1, 0};
    q.y = normalize(up - q.z * dot(up, q.z), {0, 1, 0});
    q.x = cross(q.y, q.z);
    q.width = width;
    return q;
}
