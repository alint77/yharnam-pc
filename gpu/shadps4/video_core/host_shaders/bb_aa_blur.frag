// SPDX-FileCopyrightText: Copyright 2026 yharnam-pc
// SPDX-License-Identifier: GPL-2.0-or-later

#version 450

// Fragment HLE replacement for Bloodborne PS 0xda1faca9:
// Stays 100% on the Graphics/ROP path (preserving DCC compression and HW bilinear TMU,
// zero Graphics<->Compute barrier) while hoisting the exact dark-pixel early-out
// (luma(C) < p0) BEFORE all 20 neighbor texture fetches.

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 out_color;

layout(binding = 0) uniform sampler2D u_src;

layout(push_constant) uniform Push {
    vec2 inv_dims;
    float p0; // 0.1
    float p1; // 2.44
    float p2; // 0.25
} pc;

float luma(vec3 c) {
    return c.r * 0.298999995 + c.g * 0.587000012 + c.b * 0.114;
}

vec3 tap(vec2 dpx) {
    return textureLod(u_src, uv + dpx * pc.inv_dims, 0.0).bgr;
}

void main() {
    vec3 c_raw = textureLod(u_src, uv, 0.0).rgb;
    vec3 c = c_raw.bgr;
    float l_c = luma(c);
    if (pc.p0 > l_c) {
        out_color = vec4(c_raw, 1.0);
        return;
    }

    vec3 h_near = tap(vec2(-1.5, 0.0)) + tap(vec2(1.5, 0.0));
    vec3 v_near = tap(vec2(0.0, -1.5)) + tap(vec2(0.0, 1.5));

    vec3 h_sum = h_near +
        tap(vec2(-7.5, 0.0)) + tap(vec2(-5.5, 0.0)) + tap(vec2(-3.5, 0.0)) +
        tap(vec2( 3.5, 0.0)) + tap(vec2( 5.5, 0.0)) + tap(vec2( 7.5, 0.0));
    vec3 v_sum = v_near +
        tap(vec2(0.0, -7.5)) + tap(vec2(0.0, -5.5)) + tap(vec2(0.0, -3.5)) +
        tap(vec2(0.0,  3.5)) + tap(vec2(0.0,  5.5)) + tap(vec2(0.0,  7.5));

    vec3 h_blur3 = 0.166666672 * (2.0 * h_near + 2.0 * c);
    vec3 v_blur3 = 0.166666672 * (2.0 * v_near + 2.0 * c);

    float l_vdiff = luma(0.25 * abs(2.0 * v_near - 4.0 * c));
    float l_hdiff = luma(0.25 * abs(2.0 * h_near - 4.0 * c));

    float t_h = clamp((pc.p1 * l_vdiff - pc.p2) / max(9.99999975e-5, luma(h_blur3)), 0.0, 1.0);
    vec3 c1 = mix(c, h_blur3, t_h);

    float t_v = clamp((pc.p1 * l_hdiff - pc.p2) / max(9.99999975e-5, luma(v_blur3)), 0.0, 1.0);
    vec3 c2 = mix(c1, v_blur3, t_v);

    float l_h_avg = luma(h_sum * 0.125);
    float l_v_avg = luma(v_sum * 0.125);
    float w_h = clamp(l_h_avg * 2.0 - 1.0, 0.0, 1.0);
    float w_v = clamp(l_v_avg * 2.0 - 1.0, 0.0, 1.0);

    vec3 c_out = c2;
    if (w_h + w_v > 0.0) {
        float k_v2 = clamp(pc.p1 * w_v, 0.0, 1.0);
        float k_h2 = clamp(pc.p1 * w_h, 0.0, 1.0);

        vec3 p_l = tap(vec2(-1.0, 0.0));
        vec3 p_r = tap(vec2( 1.0, 0.0));
        vec3 p_u = tap(vec2(0.0, -1.0));
        vec3 p_d = tap(vec2(0.0,  1.0));

        float l_l = luma(p_l);
        float l_r = luma(p_r);
        float l_u = luma(p_u);
        float l_d = luma(p_d);

        float d_l = l_c - l_l;
        float d_r = l_c - l_r;
        float d_u = l_c - l_u;
        float d_d = l_c - l_d;

        float a_l = (abs(d_l) <= 9.99999975e-6) ? 1.0 : clamp((l_v_avg - l_l) / d_l, 0.0, 1.0);
        float a_r = (abs(d_r) <= 9.99999975e-6) ? 1.0 : clamp((l_v_avg - l_c) / d_r + 1.0, 0.0, 1.0);
        float a_u = (abs(d_u) <= 9.99999975e-6) ? 1.0 : clamp((l_h_avg - l_u) / d_u, 0.0, 1.0);
        float a_d = (abs(d_d) <= 9.99999975e-6) ? 1.0 : clamp((l_h_avg - l_c) / d_d + 1.0, 0.0, 1.0);

        if ((a_l + a_r + a_u + a_d) == 0.0) {
            a_l = 1.0;
            a_r = 1.0;
            a_u = 1.0;
            a_d = 1.0;
        }

        vec3 tmp_lr = mix(p_r, mix(p_l, c, a_l), a_r);
        vec3 tmp_ud = mix(p_d, mix(p_u, c, a_u), a_d);
        vec3 c3 = mix(c2, tmp_lr, k_v2);
        c_out = mix(c3, tmp_ud, k_h2);
    }

    out_color = vec4(c_out.bgr, 1.0);
}
