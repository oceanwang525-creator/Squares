extern "C" __global__ void __launch_bounds__(1024) relax_fire(
    float4* __restrict__ positions,
    const float* __restrict__ lengths,
    float* __restrict__ energy,
    const int n,
    const int steps,
    const float eps_start,
    const float eps_end)
{
    __shared__ float4 pose[1024];
    __shared__ float s_p[32];
    __shared__ float s_v2[32];
    __shared__ float s_f2[32];
    __shared__ float s_dt, s_alpha, s_scale;
    __shared__ int s_pos;

    const int i = threadIdx.x;
    const int b = blockIdx.x;
    const int index = b * n + i;
    const int lane = i & 31;
    const int warp = i >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    const float halfL = lengths[b] * 0.5f;

    float px = 0.f, py = 0.f, pa = 0.f;
    float vx = 0.f, vy = 0.f, va = 0.f;
    if (i < n) {
        float4 p0 = positions[index];
        px = p0.x;
        py = p0.y;
        pa = p0.z;
    }

    if (i == 0) {
        s_dt = 0.16f;
        s_alpha = 0.12f;
        s_pos = 0;
        s_scale = 0.f;
    }

    short nbr[28];
    int ncnt = 0;
    float inv_steps = 1.f / (float)steps;

    for (int it = 0; it < steps; ++it) {
        float co = 1.f, si = 0.f;
        if (i < n) {
            sincosf(pa, &si, &co);
            pose[i] = make_float4(px, py, co, si);
        }
        __syncthreads();

        if (i < n && (it % 24 == 0)) {
            ncnt = 0;
            for (int j = 0; j < n; ++j) {
                if (j == i) continue;
                float4 q = pose[j];
                float dx = px - q.x;
                float dy = py - q.y;
                if (dx * dx + dy * dy < 2.85f && ncnt < 28) {
                    nbr[ncnt++] = (short)j;
                }
            }
        }

        float fx = 0.f, fy = 0.f, fa = 0.f;
        float err = 0.f;
        if (i < n) {
            float t_rem = 1.f - (float)it * inv_steps;
            float eps = eps_start * t_rem * t_rem + eps_end;

            float ac0 = fabsf(co), as0 = fabsf(si);
            float h = 0.5f * (ac0 + as0) - halfL;
            float wx = fmaxf(0.f, fabsf(px) + h);
            float wy = fmaxf(0.f, fabsf(py) + h);
            fx = -copysignf(wx, px);
            fy = -copysignf(wy, py);
            fa = 0.5f * (wx + wy) * (co / fmaxf(eps, ac0) * si - si / fmaxf(eps, as0) * co);
            err = wx * wx + wy * wy;

            for (int k = 0; k < ncnt; ++k) {
                int j = (int)nbr[k];
                float4 q = pose[j];
                float dx = px - q.x;
                float dy = py - q.y;
                if (dx * dx + dy * dy > 2.00001f) continue;

                float u = dx * co + dy * si;
                float v = dy * co - dx * si;
                float w = dx * q.z + dy * q.w;
                float z = dy * q.z - dx * q.w;
                float ac = co * q.z + si * q.w;
                float as = si * q.z - co * q.w;
                float m_i = fmaxf(fabsf(u), fabsf(v));
                float m_j = fmaxf(fabsf(w), fabsf(z));
                float overlap = 0.5f * (1.f + fabsf(ac) + fabsf(as)) - fmaxf(m_i, m_j);
                if (overlap <= 0.f) continue;

                bool owner = (m_i > m_j) || (m_i == m_j && i < j);
                float a_o = owner ? co : q.z;
                float s_o = owner ? si : q.w;
                float xp = owner ? u : w;
                float yp = owner ? v : z;
                float nx, ny;
                if (fabsf(xp) >= fabsf(yp)) {
                    float sgn = copysignf(1.f, xp);
                    nx = sgn * a_o;
                    ny = sgn * s_o;
                } else {
                    float sgn = copysignf(1.f, yp);
                    nx = -sgn * s_o;
                    ny = sgn * a_o;
                }
                fx += nx * overlap;
                fy += ny * overlap;
                float dr = 0.5f * (as / fmaxf(eps, fabsf(as)) * ac - ac / fmaxf(eps, fabsf(ac)) * as);
                fa += overlap * ((owner ? (dy * nx - dx * ny) : 0.f) - dr);
                err += 0.5f * overlap * overlap;
            }
        }

        float p_val = (i < n) ? (vx * fx + vy * fy + va * fa) : 0.f;
        float v2_val = (i < n) ? (vx * vx + vy * vy + va * va) : 0.f;
        float f2_val = (i < n) ? (fx * fx + fy * fy + fa * fa) : 0.f;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            p_val += __shfl_down_sync(0xffffffff, p_val, off);
            v2_val += __shfl_down_sync(0xffffffff, v2_val, off);
            f2_val += __shfl_down_sync(0xffffffff, f2_val, off);
        }
        if (lane == 0) {
            s_p[warp] = p_val;
            s_v2[warp] = v2_val;
            s_f2[warp] = f2_val;
        }
        __syncthreads();

        if (i == 0) {
            float P = 0.f, V2 = 0.f, F2 = 0.f;
            for (int w = 0; w < nwarps; ++w) {
                P += s_p[w];
                V2 += s_v2[w];
                F2 += s_f2[w];
            }
            if (P <= 0.f) {
                s_pos = 0;
                s_dt = fmaxf(0.025f, s_dt * 0.55f);
                s_alpha = 0.15f;
                s_scale = -1.f;
            } else {
                if (++s_pos > 6) {
                    s_dt = fminf(0.38f, s_dt * 1.075f);
                    s_alpha *= 0.987f;
                }
                s_scale = s_alpha * sqrtf(V2 / (F2 + 1e-30f));
            }
        }
        __syncthreads();

        if (i < n) {
            float dt = s_dt;
            float sc = s_scale;
            if (sc < 0.f) {
                vx = dt * fx;
                vy = dt * fy;
                va = dt * fa;
            } else {
                float keep = 1.f - s_alpha;
                float gain = sc + dt;
                vx = keep * vx + gain * fx;
                vy = keep * vy + gain * fy;
                va = keep * va + gain * fa;
            }
            px += fminf(0.0035f, fmaxf(-0.0035f, dt * vx));
            py += fminf(0.0035f, fmaxf(-0.0035f, dt * vy));
            pa += fminf(0.0035f, fmaxf(-0.0035f, dt * va));
            if (it == steps - 1) {
                energy[index] = err;
            }
        }
        __syncthreads();
    }

    if (i < n) {
        positions[index] = make_float4(px, py, pa, 0.f);
    }
}

extern "C" __global__ void __launch_bounds__(1024) relax_fire_f64(
    double4* __restrict__ positions,
    const double* __restrict__ lengths,
    double* __restrict__ energy,
    const int n,
    const int steps,
    const double eps_start,
    const double eps_end)
{
    __shared__ double4 pose[1024];
    __shared__ double s_p[32];
    __shared__ double s_v2[32];
    __shared__ double s_f2[32];
    __shared__ double s_dt, s_alpha, s_scale;
    __shared__ int s_pos;

    const int i = threadIdx.x;
    const int b = blockIdx.x;
    const int index = b * n + i;
    const int lane = i & 31;
    const int warp = i >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    const double halfL = lengths[b] * 0.5;

    double px = 0.0, py = 0.0, pa = 0.0;
    double vx = 0.0, vy = 0.0, va = 0.0;
    if (i < n) {
        double4 p0 = positions[index];
        px = p0.x;
        py = p0.y;
        pa = p0.z;
    }

    if (i == 0) {
        s_dt = 0.16;
        s_alpha = 0.12;
        s_pos = 0;
        s_scale = 0.0;
    }

    short nbr[28];
    int ncnt = 0;
    double inv_steps = 1.0 / (double)steps;

    for (int it = 0; it < steps; ++it) {
        double co = 1.0, si = 0.0;
        if (i < n) {
            sincos(pa, &si, &co);
            pose[i] = make_double4(px, py, co, si);
        }
        __syncthreads();

        if (i < n && (it % 24 == 0)) {
            ncnt = 0;
            for (int j = 0; j < n; ++j) {
                if (j == i) continue;
                double4 q = pose[j];
                double dx = px - q.x;
                double dy = py - q.y;
                if (dx * dx + dy * dy < 2.85 && ncnt < 28) {
                    nbr[ncnt++] = (short)j;
                }
            }
        }

        double fx = 0.0, fy = 0.0, fa = 0.0;
        double err = 0.0;
        if (i < n) {
            double t_rem = 1.0 - (double)it * inv_steps;
            double eps = eps_start * t_rem * t_rem + eps_end;

            double ac0 = fabs(co), as0 = fabs(si);
            double h = 0.5 * (ac0 + as0) - halfL;
            double wx = fmax(0.0, fabs(px) + h);
            double wy = fmax(0.0, fabs(py) + h);
            fx = -copysign(wx, px);
            fy = -copysign(wy, py);
            fa = 0.5 * (wx + wy) * (co / fmax(eps, ac0) * si - si / fmax(eps, as0) * co);
            err = wx * wx + wy * wy;

            for (int k = 0; k < ncnt; ++k) {
                int j = (int)nbr[k];
                double4 q = pose[j];
                double dx = px - q.x;
                double dy = py - q.y;
                if (dx * dx + dy * dy > 2.0000001) continue;

                double u = dx * co + dy * si;
                double v = dy * co - dx * si;
                double w = dx * q.z + dy * q.w;
                double z = dy * q.z - dx * q.w;
                double ac = co * q.z + si * q.w;
                double as = si * q.z - co * q.w;
                double m_i = fmax(fabs(u), fabs(v));
                double m_j = fmax(fabs(w), fabs(z));
                double overlap = 0.5 * (1.0 + fabs(ac) + fabs(as)) - fmax(m_i, m_j);
                if (overlap <= 0.0) continue;

                bool owner = (m_i > m_j) || (m_i == m_j && i < j);
                double a_o = owner ? co : q.z;
                double s_o = owner ? si : q.w;
                double xp = owner ? u : w;
                double yp = owner ? v : z;
                double nx, ny;
                if (fabs(xp) >= fabs(yp)) {
                    double sgn = copysign(1.0, xp);
                    nx = sgn * a_o;
                    ny = sgn * s_o;
                } else {
                    double sgn = copysign(1.0, yp);
                    nx = -sgn * s_o;
                    ny = sgn * a_o;
                }
                fx += nx * overlap;
                fy += ny * overlap;
                double dr = 0.5 * (as / fmax(eps, fabs(as)) * ac - ac / fmax(eps, fabs(ac)) * as);
                fa += overlap * ((owner ? (dy * nx - dx * ny) : 0.0) - dr);
                err += 0.5 * overlap * overlap;
            }
        }

        double p_val = (i < n) ? (vx * fx + vy * fy + va * fa) : 0.0;
        double v2_val = (i < n) ? (vx * vx + vy * vy + va * va) : 0.0;
        double f2_val = (i < n) ? (fx * fx + fy * fy + fa * fa) : 0.0;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            p_val += __shfl_down_sync(0xffffffff, p_val, off);
            v2_val += __shfl_down_sync(0xffffffff, v2_val, off);
            f2_val += __shfl_down_sync(0xffffffff, f2_val, off);
        }
        if (lane == 0) {
            s_p[warp] = p_val;
            s_v2[warp] = v2_val;
            s_f2[warp] = f2_val;
        }
        __syncthreads();

        if (i == 0) {
            double P = 0.0, V2 = 0.0, F2 = 0.0;
            for (int w = 0; w < nwarps; ++w) {
                P += s_p[w];
                V2 += s_v2[w];
                F2 += s_f2[w];
            }
            if (P <= 0.0) {
                s_pos = 0;
                s_dt = fmax(0.025, s_dt * 0.55);
                s_alpha = 0.15;
                s_scale = -1.0;
            } else {
                if (++s_pos > 6) {
                    s_dt = fmin(0.38, s_dt * 1.075);
                    s_alpha *= 0.987;
                }
                s_scale = s_alpha * sqrt(V2 / (F2 + 1e-40));
            }
        }
        __syncthreads();

        if (i < n) {
            double dt = s_dt;
            double sc = s_scale;
            if (sc < 0.0) {
                vx = dt * fx;
                vy = dt * fy;
                va = dt * fa;
            } else {
                double keep = 1.0 - s_alpha;
                double gain = sc + dt;
                vx = keep * vx + gain * fx;
                vy = keep * vy + gain * fy;
                va = keep * va + gain * fa;
            }
            px += fmin(0.003, fmax(-0.003, dt * vx));
            py += fmin(0.003, fmax(-0.003, dt * vy));
            pa += fmin(0.003, fmax(-0.003, dt * va));
            if (it == steps - 1) {
                energy[index] = err;
            }
        }
        __syncthreads();
    }

    if (i < n) {
        positions[index] = make_double4(px, py, pa, 0.0);
    }
}

extern "C" __global__ void __launch_bounds__(1024) relax_fire_ramp(
    float4* __restrict__ positions,
    const float* __restrict__ lengths_start,
    const float* __restrict__ lengths_end,
    float* __restrict__ energy,
    const int n,
    const int steps,
    const float eps_start,
    const float eps_end)
{
    __shared__ float4 pose[1024];
    __shared__ float s_p[32];
    __shared__ float s_v2[32];
    __shared__ float s_f2[32];
    __shared__ float s_dt, s_alpha, s_scale;
    __shared__ int s_pos;

    const int i = threadIdx.x;
    const int b = blockIdx.x;
    const int index = b * n + i;
    const int lane = i & 31;
    const int warp = i >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    const float L0 = lengths_start[b];
    const float L1 = lengths_end[b];

    float px = 0.f, py = 0.f, pa = 0.f;
    float vx = 0.f, vy = 0.f, va = 0.f;
    if (i < n) {
        float4 p0 = positions[index];
        px = p0.x;
        py = p0.y;
        pa = p0.z;
    }

    if (i == 0) {
        s_dt = 0.16f;
        s_alpha = 0.12f;
        s_pos = 0;
        s_scale = 0.f;
    }

    short nbr[28];
    int ncnt = 0;
    float inv_steps = 1.f / (float)steps;
    // Ramp L smoothly during first 60% of steps, then settle at L1 for last 40%
    int ramp_steps = (int)(steps * 0.6f);
    if (ramp_steps < 1) ramp_steps = 1;
    float inv_ramp = 1.f / (float)ramp_steps;

    for (int it = 0; it < steps; ++it) {
        float prog = (it < ramp_steps) ? ((float)it * inv_ramp) : 1.f;
        // Smooth cosine S-curve adiabatic compression (Lubachevsky-Stillinger / Gensane-Ryckelynck)
        float s_prog = 0.5f - 0.5f * cosf(3.14159265f * prog);
        float halfL = 0.5f * (L0 + (L1 - L0) * s_prog);

        float co = 1.f, si = 0.f;
        if (i < n) {
            sincosf(pa, &si, &co);
            pose[i] = make_float4(px, py, co, si);
        }
        __syncthreads();

        if (i < n && (it % 24 == 0)) {
            ncnt = 0;
            for (int j = 0; j < n; ++j) {
                if (j == i) continue;
                float4 q = pose[j];
                float dx = px - q.x;
                float dy = py - q.y;
                if (dx * dx + dy * dy < 2.85f && ncnt < 28) {
                    nbr[ncnt++] = (short)j;
                }
            }
        }

        float fx = 0.f, fy = 0.f, fa = 0.f;
        float err = 0.f;
        if (i < n) {
            float t_rem = 1.f - (float)it * inv_steps;
            float eps = eps_start * t_rem * t_rem + eps_end;

            float ac0 = fabsf(co), as0 = fabsf(si);
            float h = 0.5f * (ac0 + as0) - halfL;
            float wx = fmaxf(0.f, fabsf(px) + h);
            float wy = fmaxf(0.f, fabsf(py) + h);
            fx = -copysignf(wx, px);
            fy = -copysignf(wy, py);
            fa = 0.5f * (wx + wy) * (co / fmaxf(eps, ac0) * si - si / fmaxf(eps, as0) * co);
            err = wx * wx + wy * wy;

            for (int k = 0; k < ncnt; ++k) {
                int j = (int)nbr[k];
                float4 q = pose[j];
                float dx = px - q.x;
                float dy = py - q.y;
                if (dx * dx + dy * dy > 2.00001f) continue;

                float u = dx * co + dy * si;
                float v = dy * co - dx * si;
                float w = dx * q.z + dy * q.w;
                float z = dy * q.z - dx * q.w;
                float ac = co * q.z + si * q.w;
                float as = si * q.z - co * q.w;
                float m_i = fmaxf(fabsf(u), fabsf(v));
                float m_j = fmaxf(fabsf(w), fabsf(z));
                float overlap = 0.5f * (1.f + fabsf(ac) + fabsf(as)) - fmaxf(m_i, m_j);
                if (overlap <= 0.f) continue;

                bool owner = (m_i > m_j) || (m_i == m_j && i < j);
                float a_o = owner ? co : q.z;
                float s_o = owner ? si : q.w;
                float xp = owner ? u : w;
                float yp = owner ? v : z;
                float nx, ny;
                if (fabsf(xp) >= fabsf(yp)) {
                    float sgn = copysignf(1.f, xp);
                    nx = sgn * a_o;
                    ny = sgn * s_o;
                } else {
                    float sgn = copysignf(1.f, yp);
                    nx = -sgn * s_o;
                    ny = sgn * a_o;
                }
                fx += nx * overlap;
                fy += ny * overlap;
                float dr = 0.5f * (as / fmaxf(eps, fabsf(as)) * ac - ac / fmaxf(eps, fabsf(ac)) * as);
                fa += overlap * ((owner ? (dy * nx - dx * ny) : 0.f) - dr);
                err += 0.5f * overlap * overlap;
            }
        }

        float p_val = (i < n) ? (vx * fx + vy * fy + va * fa) : 0.f;
        float v2_val = (i < n) ? (vx * vx + vy * vy + va * va) : 0.f;
        float f2_val = (i < n) ? (fx * fx + fy * fy + fa * fa) : 0.f;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            p_val += __shfl_down_sync(0xffffffff, p_val, off);
            v2_val += __shfl_down_sync(0xffffffff, v2_val, off);
            f2_val += __shfl_down_sync(0xffffffff, f2_val, off);
        }
        if (lane == 0) {
            s_p[warp] = p_val;
            s_v2[warp] = v2_val;
            s_f2[warp] = f2_val;
        }
        __syncthreads();

        if (i == 0) {
            float P = 0.f, V2 = 0.f, F2 = 0.f;
            for (int w = 0; w < nwarps; ++w) {
                P += s_p[w];
                V2 += s_v2[w];
                F2 += s_f2[w];
            }
            if (P <= 0.f) {
                s_pos = 0;
                s_dt = fmaxf(0.025f, s_dt * 0.55f);
                s_alpha = 0.15f;
                s_scale = -1.f;
            } else {
                if (++s_pos > 6) {
                    s_dt = fminf(0.38f, s_dt * 1.075f);
                    s_alpha *= 0.987f;
                }
                s_scale = s_alpha * sqrtf(V2 / (F2 + 1e-30f));
            }
        }
        __syncthreads();

        if (i < n) {
            float dt = s_dt;
            float sc = s_scale;
            if (sc < 0.f) {
                vx = dt * fx;
                vy = dt * fy;
                va = dt * fa;
            } else {
                float keep = 1.f - s_alpha;
                float gain = sc + dt;
                vx = keep * vx + gain * fx;
                vy = keep * vy + gain * fy;
                va = keep * va + gain * fa;
            }
            px += fminf(0.0035f, fmaxf(-0.0035f, dt * vx));
            py += fminf(0.0035f, fmaxf(-0.0035f, dt * vy));
            pa += fminf(0.0035f, fmaxf(-0.0035f, dt * va));
            if (it == steps - 1) {
                energy[index] = err;
            }
        }
        __syncthreads();
    }

    if (i < n) {
        positions[index] = make_float4(px, py, pa, 0.f);
    }
}

extern "C" __global__ void __launch_bounds__(1024) relax_fire_f64_crush(
    double4* __restrict__ positions,
    const double* __restrict__ lx_crush,
    const double* __restrict__ ly_crush,
    const double* __restrict__ l_end,
    double* __restrict__ energy,
    const int n,
    const int crush_steps,
    const int ramp_steps,
    const int release_steps,
    const double eps_start,
    const double eps_end)
{
    __shared__ double4 pose[1024];
    __shared__ double s_p[32], s_v2[32], s_f2[32];
    __shared__ double s_dt, s_alpha, s_scale;
    __shared__ int s_pos;

    const int i = threadIdx.x;
    const int b = blockIdx.x;
    const int index = b * n + i;
    const int lane = i & 31;
    const int warp = i >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;

    const double hLx0 = lx_crush[b] * 0.5;
    const double hLy0 = ly_crush[b] * 0.5;
    const double hLe  = l_end[b] * 0.5;
    const int total_steps = crush_steps + release_steps;

    double px = 0.0, py = 0.0, pa = 0.0;
    double vx = 0.0, vy = 0.0, va = 0.0;
    if (i < n) {
        double4 p0 = positions[index];
        px = p0.x; py = p0.y; pa = p0.z;
    }
    if (i == 0) {
        s_dt = 0.16; s_alpha = 0.12; s_pos = 0; s_scale = 0.0;
    }

    short nbr[28];
    int ncnt = 0;

    for (int it = 0; it < total_steps; ++it) {
        if (it == crush_steps) {
            vx = 0.0; vy = 0.0; va = 0.0;
            if (i == 0) { s_dt = 0.16; s_alpha = 0.12; s_pos = 0; s_scale = 0.0; }
        }

        double halfLx, halfLy, eps;
        if (it < crush_steps) {
            halfLx = hLx0;
            halfLy = hLy0;
            double tr = 1.0 - (double)it / (double)(crush_steps > 0 ? crush_steps : 1);
            eps = eps_start * tr * tr + eps_end;
        } else {
            int rit = it - crush_steps;
            if (ramp_steps > 0 && rit < ramp_steps) {
                double u = (double)rit / (double)ramp_steps;
                double s = 0.5 * (1.0 - cos(3.14159265358979323846 * u));
                halfLx = hLx0 + (hLe - hLx0) * s;
                halfLy = hLy0 + (hLe - hLy0) * s;
            } else {
                halfLx = hLe;
                halfLy = hLe;
            }
            double tr = 1.0 - (double)rit / (double)(release_steps > 0 ? release_steps : 1);
            eps = eps_start * tr * tr + eps_end;
        }

        double co = 1.0, si = 0.0;
        if (i < n) {
            sincos(pa, &si, &co);
            pose[i] = make_double4(px, py, co, si);
        }
        __syncthreads();

        if (i < n && ((it % 32 == 0) || (it == crush_steps))) {
            ncnt = 0;
            for (int j = 0; j < n; ++j) {
                if (j == i) continue;
                double4 q = pose[j];
                double dx = px - q.x;
                double dy = py - q.y;
                if (dx * dx + dy * dy < 2.85 && ncnt < 28) {
                    nbr[ncnt++] = (short)j;
                }
            }
        }

        double fx = 0.0, fy = 0.0, fa = 0.0;
        double err = 0.0;
        if (i < n) {
            double ac0 = fabs(co), as0 = fabs(si);
            double rad_s = 0.5 * (ac0 + as0);
            double wx = fmax(0.0, fabs(px) + rad_s - halfLx);
            double wy = fmax(0.0, fabs(py) + rad_s - halfLy);
            fx = -copysign(wx, px);
            fy = -copysign(wy, py);
            fa = 0.5 * (wx + wy) * (co / fmax(eps, ac0) * si - si / fmax(eps, as0) * co);
            err = wx * wx + wy * wy;

            for (int k = 0; k < ncnt; ++k) {
                int j = (int)nbr[k];
                double4 q = pose[j];
                double dx = px - q.x;
                double dy = py - q.y;
                if (dx * dx + dy * dy > 2.0000001) continue;

                double u = dx * co + dy * si;
                double v = dy * co - dx * si;
                double w = dx * q.z + dy * q.w;
                double z = dy * q.z - dx * q.w;
                double ac = co * q.z + si * q.w;
                double as = si * q.z - co * q.w;
                double m_i = fmax(fabs(u), fabs(v));
                double m_j = fmax(fabs(w), fabs(z));
                double overlap = 0.5 * (1.0 + fabs(ac) + fabs(as)) - fmax(m_i, m_j);
                if (overlap <= 0.0) continue;

                bool owner = (m_i > m_j) || (m_i == m_j && i < j);
                double a_o = owner ? co : q.z;
                double s_o = owner ? si : q.w;
                double xp = owner ? u : w;
                double yp = owner ? v : z;
                double nx, ny;
                if (fabs(xp) >= fabs(yp)) {
                    double sgn = copysign(1.0, xp);
                    nx = sgn * a_o; ny = sgn * s_o;
                } else {
                    double sgn = copysign(1.0, yp);
                    nx = -sgn * s_o; ny = sgn * a_o;
                }
                fx += nx * overlap;
                fy += ny * overlap;
                double dr = 0.5 * (as / fmax(eps, fabs(as)) * ac - ac / fmax(eps, fabs(ac)) * as);
                fa += overlap * ((owner ? (dy * nx - dx * ny) : 0.0) - dr);
                err += 0.5 * overlap * overlap;
            }
        }

        double p_val = (i < n) ? (vx * fx + vy * fy + va * fa) : 0.0;
        double v2_val = (i < n) ? (vx * vx + vy * vy + va * va) : 0.0;
        double f2_val = (i < n) ? (fx * fx + fy * fy + fa * fa) : 0.0;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            p_val += __shfl_down_sync(0xffffffff, p_val, off);
            v2_val += __shfl_down_sync(0xffffffff, v2_val, off);
            f2_val += __shfl_down_sync(0xffffffff, f2_val, off);
        }
        if (lane == 0) {
            s_p[warp] = p_val; s_v2[warp] = v2_val; s_f2[warp] = f2_val;
        }
        __syncthreads();

        if (i == 0) {
            double P = 0.0, V2 = 0.0, F2 = 0.0;
            for (int w = 0; w < nwarps; ++w) { P += s_p[w]; V2 += s_v2[w]; F2 += s_f2[w]; }
            if (P <= 0.0) {
                s_pos = 0; s_dt = fmax(0.025, s_dt * 0.55); s_alpha = 0.15; s_scale = -1.0;
            } else {
                if (++s_pos > 6) { s_dt = fmin(0.38, s_dt * 1.075); s_alpha *= 0.987; }
                s_scale = s_alpha * sqrt(V2 / (F2 + 1e-40));
            }
        }
        __syncthreads();

        if (i < n) {
            double dt = s_dt, sc = s_scale;
            if (sc < 0.0) {
                vx = dt * fx; vy = dt * fy; va = dt * fa;
            } else {
                double keep = 1.0 - s_alpha, gain = sc + dt;
                vx = keep * vx + gain * fx;
                vy = keep * vy + gain * fy;
                va = keep * va + gain * fa;
            }
            px += fmin(0.003, fmax(-0.003, dt * vx));
            py += fmin(0.003, fmax(-0.003, dt * vy));
            pa += fmin(0.003, fmax(-0.003, dt * va));
            if (it == total_steps - 1) energy[index] = err;
        }
        __syncthreads();
    }
    if (i < n) positions[index] = make_double4(px, py, pa, 0.0);
}

extern "C" __global__ void __launch_bounds__(1024) relax_fire_f32_crush(
    float4* __restrict__ positions,
    const float* __restrict__ lx_crush,
    const float* __restrict__ ly_crush,
    const float* __restrict__ l_end,
    float* __restrict__ energy,
    const int n,
    const int crush_steps,
    const int ramp_steps,
    const int release_steps,
    const float eps_start,
    const float eps_end)
{
    __shared__ float4 pose[1024];
    __shared__ float s_p[32], s_v2[32], s_f2[32];
    __shared__ float s_dt, s_alpha, s_scale, s_accum_disp;
    __shared__ int s_pos, s_rebuild;

    const int i = threadIdx.x;
    const int b = blockIdx.x;
    const int index = b * n + i;
    const int lane = i & 31;
    const int warp = i >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;

    const float hLx0 = lx_crush[b] * 0.5f;
    const float hLy0 = ly_crush[b] * 0.5f;
    const float hLe  = l_end[b] * 0.5f;
    const int total_steps = crush_steps + release_steps;

    float px = 0.f, py = 0.f, pa = 0.f;
    float vx = 0.f, vy = 0.f, va = 0.f;
    if (i < n) {
        float4 p0 = positions[index];
        px = p0.x; py = p0.y; pa = p0.z;
    }
    if (i == 0) {
        s_dt = 0.16f; s_alpha = 0.12f; s_pos = 0; s_scale = 0.f;
        s_accum_disp = 1.0f; s_rebuild = 1;
    }

    short nbr[28];
    int ncnt = 0;
    const float inv_crush = 1.0f / (float)(crush_steps > 0 ? crush_steps : 1);
    const float inv_rel   = 1.0f / (float)(release_steps > 0 ? release_steps : 1);
    const float inv_ramp  = 1.0f / (float)(ramp_steps > 0 ? ramp_steps : 1);

    for (int it = 0; it < total_steps; ++it) {
        if (it == crush_steps) {
            vx = 0.f; vy = 0.f; va = 0.f;
            if (i == 0) { s_dt = 0.16f; s_alpha = 0.12f; s_pos = 0; s_scale = 0.f; s_rebuild = 1; s_accum_disp = 0.f; }
        }

        float halfLx, halfLy, eps;
        if (it < crush_steps) {
            halfLx = hLx0;
            halfLy = hLy0;
            float tr = 1.0f - (float)it * inv_crush;
            eps = eps_start * tr * tr + eps_end;
        } else {
            int rit = it - crush_steps;
            if (ramp_steps > 0 && rit < ramp_steps) {
                float u = (float)rit * inv_ramp;
                float s = 0.5f * (1.0f - cosf(3.14159265f * u));
                halfLx = hLx0 + (hLe - hLx0) * s;
                halfLy = hLy0 + (hLe - hLy0) * s;
            } else {
                halfLx = hLe;
                halfLy = hLe;
            }
            float tr = 1.0f - (float)rit * inv_rel;
            eps = eps_start * tr * tr + eps_end;
        }

        float co = 1.f, si = 0.f;
        if (i < n) {
            sincosf(pa, &si, &co);
            pose[i] = make_float4(px, py, co, si);
        }
        __syncthreads();

        if (s_rebuild) {
            if (i < n) {
                ncnt = 0;
                for (int j = 0; j < n; ++j) {
                    if (j == i) continue;
                    float4 q = pose[j];
                    float dx = px - q.x;
                    float dy = py - q.y;
                    if (dx * dx + dy * dy < 2.85f && ncnt < 28) {
                        nbr[ncnt++] = (short)j;
                    }
                }
            }
            __syncthreads();
            if (i == 0) { s_rebuild = 0; s_accum_disp = 0.f; }
        }

        float fx = 0.f, fy = 0.f, fa = 0.f;
        float err = 0.f;
        if (i < n) {
            float ac0 = fabsf(co), as0 = fabsf(si);
            float rad_s = 0.5f * (ac0 + as0);
            float wx = fmaxf(0.f, fabsf(px) + rad_s - halfLx);
            float wy = fmaxf(0.f, fabsf(py) + rad_s - halfLy);
            if (wx + wy > 0.f) {
                fx = -copysignf(wx, px);
                fy = -copysignf(wy, py);
                fa = 0.5f * (wx + wy) * (co / fmaxf(eps, ac0) * si - si / fmaxf(eps, as0) * co);
                err = wx * wx + wy * wy;
            }

            for (int k = 0; k < ncnt; ++k) {
                int j = (int)nbr[k];
                float4 q = pose[j];
                float dx = px - q.x;
                float dy = py - q.y;
                if (dx * dx + dy * dy > 2.00001f) continue;

                float u = dx * co + dy * si;
                float v = dy * co - dx * si;
                float w = dx * q.z + dy * q.w;
                float z = dy * q.z - dx * q.w;
                float ac = co * q.z + si * q.w;
                float as = si * q.z - co * q.w;
                float m_i = fmaxf(fabsf(u), fabsf(v));
                float m_j = fmaxf(fabsf(w), fabsf(z));
                float overlap = 0.5f * (1.f + fabsf(ac) + fabsf(as)) - fmaxf(m_i, m_j);
                if (overlap <= 0.f) continue;

                bool owner = (m_i > m_j) || (m_i == m_j && i < j);
                float a_o = owner ? co : q.z;
                float s_o = owner ? si : q.w;
                float xp = owner ? u : w;
                float yp = owner ? v : z;
                float nx, ny;
                if (fabsf(xp) >= fabsf(yp)) {
                    float sgn = copysignf(1.f, xp);
                    nx = sgn * a_o; ny = sgn * s_o;
                } else {
                    float sgn = copysignf(1.f, yp);
                    nx = -sgn * s_o; ny = sgn * a_o;
                }
                fx += nx * overlap;
                fy += ny * overlap;
                float dr = 0.5f * (as / fmaxf(eps, fabsf(as)) * ac - ac / fmaxf(eps, fabsf(ac)) * as);
                fa += overlap * ((owner ? (dy * nx - dx * ny) : 0.f) - dr);
                err += 0.5f * overlap * overlap;
            }
        }

        float p_val = (i < n) ? (vx * fx + vy * fy + va * fa) : 0.f;
        float v2_val = (i < n) ? (vx * vx + vy * vy + va * va) : 0.f;
        float f2_val = (i < n) ? (fx * fx + fy * fy + fa * fa) : 0.f;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            p_val += __shfl_down_sync(0xffffffff, p_val, off);
            v2_val += __shfl_down_sync(0xffffffff, v2_val, off);
            f2_val += __shfl_down_sync(0xffffffff, f2_val, off);
        }
        if (lane == 0) {
            s_p[warp] = p_val; s_v2[warp] = v2_val; s_f2[warp] = f2_val;
        }
        __syncthreads();

        if (i == 0) {
            float P = 0.f, V2 = 0.f, F2 = 0.f;
            for (int w = 0; w < nwarps; ++w) { P += s_p[w]; V2 += s_v2[w]; F2 += s_f2[w]; }
            if (P <= 0.f) {
                s_pos = 0; s_dt = fmaxf(0.025f, s_dt * 0.55f); s_alpha = 0.15f; s_scale = -1.f;
            } else {
                if (++s_pos > 6) { s_dt = fminf(0.38f, s_dt * 1.075f); s_alpha *= 0.987f; }
                s_scale = s_alpha * sqrtf(V2 / (F2 + 1e-30f));
            }
        }
        __syncthreads();

        float step_d = 0.f;
        if (i < n) {
            float dt = s_dt, sc = s_scale;
            if (sc < 0.f) {
                vx = dt * fx; vy = dt * fy; va = dt * fa;
            } else {
                float keep = 1.f - s_alpha, gain = sc + dt;
                vx = keep * vx + gain * fx;
                vy = keep * vy + gain * fy;
                va = keep * va + gain * fa;
            }
            float dx_s = fminf(0.003f, fmaxf(-0.003f, dt * vx));
            float dy_s = fminf(0.003f, fmaxf(-0.003f, dt * vy));
            float da_s = fminf(0.003f, fmaxf(-0.003f, dt * va));
            px += dx_s; py += dy_s; pa += da_s;
            step_d = fmaxf(fabsf(dx_s), fabsf(dy_s));
            if (it == total_steps - 1) energy[index] = err;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o = __shfl_down_sync(0xffffffff, step_d, off);
            if (o > step_d) step_d = o;
        }
        if (lane == 0) s_p[warp] = step_d;
        __syncthreads();
        if (i == 0) {
            float md = 0.f;
            for (int w = 0; w < nwarps; ++w) if (s_p[w] > md) md = s_p[w];
            s_accum_disp += md;
            if (s_accum_disp > 0.085f) s_rebuild = 1;
        }
        __syncthreads();
    }
    if (i < n) positions[index] = make_float4(px, py, pa, 0.f);
}

extern "C" __global__ void __launch_bounds__(1024) relax_fire_f32_varL(
    float4* __restrict__ positions,
    float* __restrict__ lengths,
    float* __restrict__ energy,
    const int n,
    const int steps,
    const float gamma_start,
    const float gamma_end)
{
    __shared__ float4 pose[1024];
    __shared__ float s_p[32], s_v2[32], s_f2[32], s_wsum[32];
    __shared__ float s_dt, s_alpha, s_scale, s_halfL, s_vL, s_accum_disp;
    __shared__ int s_pos, s_rebuild;

    const int i = threadIdx.x;
    const int b = blockIdx.x;
    const int index = b * n + i;
    const int lane = i & 31;
    const int warp = i >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;

    float px = 0.f, py = 0.f, pa = 0.f;
    float vx = 0.f, vy = 0.f, va = 0.f;
    if (i < n) {
        float4 p0 = positions[index];
        px = p0.x; py = p0.y; pa = p0.z;
    }
    if (i == 0) {
        s_dt = 0.16f; s_alpha = 0.12f; s_pos = 0; s_scale = 0.f;
        s_halfL = lengths[b] * 0.5f;
        s_vL = 0.f;
        s_accum_disp = 1.0f; s_rebuild = 1;
    }
    __syncthreads();

    short nbr[28];
    int ncnt = 0;
    const float sqrtM = sqrtf(fmaxf(25.f, 2.5f * sqrtf((float)n)));
    const float invSqrtM = 1.0f / sqrtM;
    const float log_ratio = logf(gamma_end / gamma_start);
    const float inv_steps = 1.0f / (float)steps;

    for (int it = 0; it < steps; ++it) {
        float halfL = s_halfL;
        float co = 1.f, si = 0.f;
        if (i < n) {
            sincosf(pa, &si, &co);
            pose[i] = make_float4(px, py, co, si);
        }
        __syncthreads();

        if (s_rebuild) {
            if (i < n) {
                ncnt = 0;
                for (int j = 0; j < n; ++j) {
                    if (j == i) continue;
                    float4 q = pose[j];
                    float dx = px - q.x;
                    float dy = py - q.y;
                    if (dx * dx + dy * dy < 2.85f && ncnt < 28) {
                        nbr[ncnt++] = (short)j;
                    }
                }
            }
            __syncthreads();
            if (i == 0) { s_rebuild = 0; s_accum_disp = 0.f; }
        }

        float fx = 0.f, fy = 0.f, fa = 0.f;
        float err = 0.f, wloc = 0.f;
        if (i < n) {
            float tr = 1.f - (float)it * inv_steps;
            float eps = 0.00004f * tr * tr + 1e-7f;

            float ac0 = fabsf(co), as0 = fabsf(si);
            float h = 0.5f * (ac0 + as0) - halfL;
            float wx = fmaxf(0.f, fabsf(px) + h);
            float wy = fmaxf(0.f, fabsf(py) + h);
            wloc = wx + wy;
            if (wloc > 0.f) {
                fx = -copysignf(wx, px);
                fy = -copysignf(wy, py);
                fa = 0.5f * wloc * (co / fmaxf(eps, ac0) * si - si / fmaxf(eps, as0) * co);
                err = wx * wx + wy * wy;
            }

            for (int k = 0; k < ncnt; ++k) {
                int j = (int)nbr[k];
                float4 q = pose[j];
                float dx = px - q.x;
                float dy = py - q.y;
                if (dx * dx + dy * dy > 2.00001f) continue;

                float u = dx * co + dy * si;
                float v = dy * co - dx * si;
                float w = dx * q.z + dy * q.w;
                float z = dy * q.z - dx * q.w;
                float ac = co * q.z + si * q.w;
                float as = si * q.z - co * q.w;
                float m_i = fmaxf(fabsf(u), fabsf(v));
                float m_j = fmaxf(fabsf(w), fabsf(z));
                float overlap = 0.5f * (1.f + fabsf(ac) + fabsf(as)) - fmaxf(m_i, m_j);
                if (overlap <= 0.f) continue;

                bool owner = (m_i > m_j) || (m_i == m_j && i < j);
                float a_o = owner ? co : q.z;
                float s_o = owner ? si : q.w;
                float xp = owner ? u : w;
                float yp = owner ? v : z;
                float nx, ny;
                if (fabsf(xp) >= fabsf(yp)) {
                    float sgn = copysignf(1.f, xp);
                    nx = sgn * a_o; ny = sgn * s_o;
                } else {
                    float sgn = copysignf(1.f, yp);
                    nx = -sgn * s_o; ny = sgn * a_o;
                }
                fx += nx * overlap;
                fy += ny * overlap;
                float dr = 0.5f * (as / fmaxf(eps, fabsf(as)) * ac - ac / fmaxf(eps, fabsf(ac)) * as);
                fa += overlap * ((owner ? (dy * nx - dx * ny) : 0.f) - dr);
                err += 0.5f * overlap * overlap;
            }
        }

        float p_val = (i < n) ? (vx * fx + vy * fy + va * fa) : 0.f;
        float v2_val = (i < n) ? (vx * vx + vy * vy + va * va) : 0.f;
        float f2_val = (i < n) ? (fx * fx + fy * fy + fa * fa) : 0.f;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            p_val += __shfl_down_sync(0xffffffff, p_val, off);
            v2_val += __shfl_down_sync(0xffffffff, v2_val, off);
            f2_val += __shfl_down_sync(0xffffffff, f2_val, off);
            wloc += __shfl_down_sync(0xffffffff, wloc, off);
        }
        if (lane == 0) {
            s_p[warp] = p_val; s_v2[warp] = v2_val; s_f2[warp] = f2_val; s_wsum[warp] = wloc;
        }
        __syncthreads();

        if (i == 0) {
            float P = 0.f, V2 = 0.f, F2 = 0.f, W = 0.f;
            for (int w = 0; w < nwarps; ++w) {
                P += s_p[w]; V2 += s_v2[w]; F2 += s_f2[w]; W += s_wsum[w];
            }
            float gamma = gamma_start * expf(log_ratio * ((float)it * inv_steps));
            float fL = (W - gamma) * invSqrtM;
            float vL = s_vL;
            P += vL * fL; V2 += vL * vL; F2 += fL * fL;
            if (P <= 0.f) {
                s_pos = 0; s_dt = fmaxf(0.025f, s_dt * 0.55f); s_alpha = 0.15f; s_scale = -1.f;
                vL = s_dt * fL;
            } else {
                if (++s_pos > 6) { s_dt = fminf(0.38f, s_dt * 1.075f); s_alpha *= 0.987f; }
                s_scale = s_alpha * sqrtf(V2 / (F2 + 1e-30f));
                vL = (1.f - s_alpha) * vL + (s_scale + s_dt) * fL;
            }
            s_vL = vL;
            float dL_step = s_dt * vL * invSqrtM;
            s_halfL += fminf(0.0006f, fmaxf(-0.0006f, dL_step));
        }
        __syncthreads();

        float step_d = 0.f;
        if (i < n) {
            float dt = s_dt, sc = s_scale;
            if (sc < 0.f) {
                vx = dt * fx; vy = dt * fy; va = dt * fa;
            } else {
                float keep = 1.f - s_alpha, gain = sc + dt;
                vx = keep * vx + gain * fx;
                vy = keep * vy + gain * fy;
                va = keep * va + gain * fa;
            }
            float dx_s = fminf(0.003f, fmaxf(-0.003f, dt * vx));
            float dy_s = fminf(0.003f, fmaxf(-0.003f, dt * vy));
            float da_s = fminf(0.003f, fmaxf(-0.003f, dt * va));
            px += dx_s; py += dy_s; pa += da_s;
            step_d = fmaxf(fabsf(dx_s), fabsf(dy_s));
            if (it == steps - 1) energy[index] = err;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o = __shfl_down_sync(0xffffffff, step_d, off);
            if (o > step_d) step_d = o;
        }
        if (lane == 0) s_p[warp] = step_d;
        __syncthreads();
        if (i == 0) {
            float md = 0.f;
            for (int w = 0; w < nwarps; ++w) if (s_p[w] > md) md = s_p[w];
            s_accum_disp += md;
            if (s_accum_disp > 0.085f) s_rebuild = 1;
        }
        __syncthreads();
    }
    if (i < n) positions[index] = make_float4(px, py, pa, 0.f);
    if (i == 0) lengths[b] = s_halfL * 2.f;
}

extern "C" __global__ void __launch_bounds__(1024) relax_fire_f64_varL(
    double4* __restrict__ positions,
    double* __restrict__ lengths,
    double* __restrict__ energy,
    const int n,
    const int steps,
    const double gamma_start,
    const double gamma_end)
{
    __shared__ double4 pose[1024];
    __shared__ double s_p[32], s_v2[32], s_f2[32], s_wsum[32];
    __shared__ float s_md[32];
    __shared__ double s_dt, s_alpha, s_scale, s_halfL, s_vL;
    __shared__ float s_accum_disp;
    __shared__ int s_pos, s_rebuild;

    const int i = threadIdx.x;
    const int b = blockIdx.x;
    const int index = b * n + i;
    const int lane = i & 31;
    const int warp = i >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;

    double px = 0.0, py = 0.0, pa = 0.0;
    double vx = 0.0, vy = 0.0, va = 0.0;
    double co = 1.0, si = 0.0;
    if (i < n) {
        double4 p0 = positions[index];
        px = p0.x; py = p0.y; pa = p0.z;
        sincos(pa, &si, &co);
    }
    if (i == 0) {
        s_dt = 0.16; s_alpha = 0.12; s_pos = 0; s_scale = 0.0;
        s_halfL = lengths[b] * 0.5;
        s_vL = 0.0;
        s_accum_disp = 1.0f; s_rebuild = 1;
    }
    __syncthreads();

    short nbr[28];
    int ncnt = 0;
    const double sqrtM = sqrt(fmax(25.0, 2.5 * sqrt((double)n)));
    const double invSqrtM = 1.0 / sqrtM;
    const double log_ratio = log(gamma_end / gamma_start);
    const double inv_steps = 1.0 / (double)steps;

    for (int it = 0; it < steps; ++it) {
        double halfL = s_halfL;
        float fx_i = 0.f, fy_i = 0.f, fc_i = 1.f, fs_i = 0.f;
        if (i < n) {
            if ((it & 31) == 0) {
                sincos(pa, &si, &co);
            }
            pose[i] = make_double4(px, py, co, si);
            fx_i = (float)px; fy_i = (float)py; fc_i = (float)co; fs_i = (float)si;
        }
        __syncthreads();

        if (s_rebuild) {
            if (i < n) {
                ncnt = 0;
                for (int j = 0; j < n; ++j) {
                    if (j == i) continue;
                    double4 q = pose[j];
                    float dx = fx_i - (float)q.x;
                    float dy = fy_i - (float)q.y;
                    if (dx * dx + dy * dy < 2.85f && ncnt < 28) {
                        nbr[ncnt++] = (short)j;
                    }
                }
            }
            __syncthreads();
            if (i == 0) { s_rebuild = 0; s_accum_disp = 0.f; }
        }

        double fx = 0.0, fy = 0.0, fa = 0.0;
        double err = 0.0, wloc = 0.0;
        if (i < n) {
            // v13 Kink-Free 4-Corner Rigid-Body Wall Forces (ZERO eps cusp!)
            double r0x = 0.5 * (co - si), r0y = 0.5 * (si + co);
            double r1x = 0.5 * (-co - si), r1y = 0.5 * (-si + co);
            double rx4[4] = {r0x, r1x, -r0x, -r1x};
            double ry4[4] = {r0y, r1y, -r0y, -r1y};
            #pragma unroll
            for (int c_i = 0; c_i < 4; ++c_i) {
                double cx = px + rx4[c_i], cy = py + ry4[c_i];
                double wxp = fmax(0.0, cx - halfL), wxm = fmax(0.0, -cx - halfL);
                double wyp = fmax(0.0, cy - halfL), wym = fmax(0.0, -cy - halfL);
                double fkx = wxm - wxp, fky = wym - wyp;
                fx += fkx; fy += fky;
                fa += rx4[c_i] * fky - ry4[c_i] * fkx;
                err += wxp * wxp + wxm * wxm + wyp * wyp + wym * wym;
                wloc += wxp + wxm + wyp + wym;
            }

            for (int k = 0; k < ncnt; ++k) {
                int j = (int)nbr[k];
                double4 q = pose[j];
                float dx3 = fx_i - (float)q.x;
                float dy3 = fy_i - (float)q.y;
                if (dx3 * dx3 + dy3 * dy3 > 2.001f) continue;

                float qc = (float)q.z, qs = (float)q.w;
                float u3 = dx3 * fc_i + dy3 * fs_i;
                float v3 = dy3 * fc_i - dx3 * fs_i;
                float w3 = dx3 * qc + dy3 * qs;
                float z3 = dy3 * qc - dx3 * qs;
                float ac3 = fabsf(fc_i * qc + fs_i * qs);
                float as3 = fabsf(fs_i * qc - fc_i * qs);
                float m3 = fmaxf(fmaxf(fabsf(u3), fabsf(v3)), fmaxf(fabsf(w3), fabsf(z3)));
                if (0.5f * (1.f + ac3 + as3) - m3 < -2.0e-4f) continue;

                double dx = px - q.x;
                double dy = py - q.y;
                if (dx * dx + dy * dy > 2.0000001) continue;

                double u = dx * co + dy * si;
                double v = dy * co - dx * si;
                double w = dx * q.z + dy * q.w;
                double z = dy * q.z - dx * q.w;
                double ac = co * q.z + si * q.w;
                double as = si * q.z - co * q.w;
                double m_i = fmax(fabs(u), fabs(v));
                double m_j = fmax(fabs(w), fabs(z));
                double overlap = 0.5 * (1.0 + fabs(ac) + fabs(as)) - fmax(m_i, m_j);
                if (overlap <= 0.0) continue;

                bool owner = (m_i > m_j) || (m_i == m_j && i < j);
                double a_o = owner ? co : q.z;
                double s_o = owner ? si : q.w;
                double xp = owner ? u : w;
                double yp = owner ? v : z;
                double nx, ny;
                if (fabs(xp) >= fabs(yp)) {
                    double sgn = copysign(1.0, xp);
                    nx = sgn * a_o; ny = sgn * s_o;
                } else {
                    double sgn = copysign(1.0, yp);
                    nx = -sgn * s_o; ny = sgn * a_o;
                }
                // v13 Kink-Free 4-Corner Pair Forces (exact Newton 3rd law, ZERO eps cusp!)
                if (owner) {
                    double q0x = 0.5 * (q.z - q.w), q0y = 0.5 * (q.w + q.z);
                    double q1x = 0.5 * (-q.z - q.w), q1y = 0.5 * (-q.w + q.z);
                    double qx4[4] = {q0x, q1x, -q0x, -q1x};
                    double qy4[4] = {q0y, q1y, -q0y, -q1y};
                    #pragma unroll
                    for (int c_j = 0; c_j < 4; ++c_j) {
                        double dkx = q.x + qx4[c_j] - px, dky = q.y + qy4[c_j] - py;
                        double pk = 0.5 + nx * dkx + ny * dky;
                        if (pk > 0.0) {
                            fx += pk * nx; fy += pk * ny;
                            fa += pk * (ny * dkx - nx * dky);
                            err += 0.5 * pk * pk;
                        }
                    }
                } else {
                    #pragma unroll
                    for (int c_i = 0; c_i < 4; ++c_i) {
                        double dkx = px + rx4[c_i] - q.x, dky = py + ry4[c_i] - q.y;
                        double pk = 0.5 - (nx * dkx + ny * dky);
                        if (pk > 0.0) {
                            fx += pk * nx; fy += pk * ny;
                            fa += pk * (rx4[c_i] * ny - ry4[c_i] * nx);
                            err += 0.5 * pk * pk;
                        }
                    }
                }
            }
        }

        // Physical rotational inertia I = 0.25 (inv_I = 4.0)
        double p_val = (i < n) ? (vx * fx + vy * fy + va * fa) : 0.0;
        double v2_val = (i < n) ? (vx * vx + vy * vy + 0.25 * va * va) : 0.0;
        double f2_val = (i < n) ? (fx * fx + fy * fy + 4.0 * fa * fa) : 0.0;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            p_val += __shfl_down_sync(0xffffffff, p_val, off);
            v2_val += __shfl_down_sync(0xffffffff, v2_val, off);
            f2_val += __shfl_down_sync(0xffffffff, f2_val, off);
            wloc += __shfl_down_sync(0xffffffff, wloc, off);
        }
        if (lane == 0) {
            s_p[warp] = p_val; s_v2[warp] = v2_val; s_f2[warp] = f2_val; s_wsum[warp] = wloc;
        }
        __syncthreads();

        if (i == 0) {
            double P = 0.0, V2 = 0.0, F2 = 0.0, W = 0.0;
            for (int w = 0; w < nwarps; ++w) {
                P += s_p[w]; V2 += s_v2[w]; F2 += s_f2[w]; W += s_wsum[w];
            }
            double gamma = gamma_start * exp(log_ratio * ((double)it * inv_steps));
            double fL = (W - gamma) * invSqrtM;
            double vL = s_vL;
            P += vL * fL;
            V2 += vL * vL;
            F2 += fL * fL;
            if (P <= 0.0) {
                s_pos = 0; s_dt = fmax(0.025, s_dt * 0.55); s_alpha = 0.15; s_scale = -1.0;
                vL = s_dt * fL;
            } else {
                if (++s_pos > 6) { s_dt = fmin(0.38, s_dt * 1.075); s_alpha *= 0.987; }
                s_scale = s_alpha * sqrt(V2 / (F2 + 1e-40));
                vL = (1.0 - s_alpha) * vL + (s_scale + s_dt) * fL;
            }
            s_vL = vL;
            double dL_step = s_dt * vL * invSqrtM;
            s_halfL += fmin(0.0006, fmax(-0.0006, dL_step));
        }
        __syncthreads();

        float step_d = 0.f;
        if (i < n) {
            double dt = s_dt, sc = s_scale;
            if (sc < 0.0) {
                vx = dt * fx; vy = dt * fy; va = dt * (4.0 * fa);
            } else {
                double keep = 1.0 - s_alpha, gain = sc + dt;
                vx = keep * vx + gain * fx;
                vy = keep * vy + gain * fy;
                va = keep * va + gain * (4.0 * fa);
            }
            double dx_s = fmin(0.003, fmax(-0.003, dt * vx));
            double dy_s = fmin(0.003, fmax(-0.003, dt * vy));
            double da_s = fmin(0.006, fmax(-0.006, dt * va));
            px += dx_s; py += dy_s; pa += da_s;
            double d2 = da_s * da_s;
            double dc = 1.0 - d2 * (0.5 - d2 * (1.0 / 24.0));
            double ds = da_s * (1.0 - d2 * (1.0 / 6.0));
            double nco = co * dc - si * ds;
            double nsi = si * dc + co * ds;
            co = nco; si = nsi;
            step_d = fmaxf(fabsf((float)dx_s), fabsf((float)dy_s));
            if (it == steps - 1) energy[index] = err;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o = __shfl_down_sync(0xffffffff, step_d, off);
            if (o > step_d) step_d = o;
        }
        if (lane == 0) s_md[warp] = step_d;
        __syncthreads();
        if (i == 0) {
            float md = 0.f;
            for (int w = 0; w < nwarps; ++w) if (s_md[w] > md) md = s_md[w];
            s_accum_disp += md;
            if (s_accum_disp > 0.085f) s_rebuild = 1;
        }
        __syncthreads();
    }
    if (i < n) positions[index] = make_double4(px, py, pa, 0.0);
    if (i == 0) lengths[b] = s_halfL * 2.0;
}

__device__ __forceinline__ unsigned int sa_xorshift32(unsigned int &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

__device__ __forceinline__ float sa_rand_u01(unsigned int &s) {
    return (float)(sa_xorshift32(s) >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float sa_pair_pen(float dx, float dy, float c1, float s1, float c2, float s2) {
    float u = dx * c1 + dy * s1;
    float v = dy * c1 - dx * s1;
    float w = dx * c2 + dy * s2;
    float z = dy * c2 - dx * s2;
    float ac = fabsf(c1 * c2 + s1 * s2);
    float as = fabsf(s1 * c2 - c1 * s2);
    float m = fmaxf(fmaxf(fabsf(u), fabsf(v)), fmaxf(fabsf(w), fabsf(z)));
    float ov = 0.5f * (1.0f + ac + as) - m;
    return (ov > 0.0f) ? (ov * ov) : 0.0f;
}

__device__ __forceinline__ float sa_wall_pen(float x, float y, float co, float si, float halfL) {
    float h = 0.5f * (fabsf(co) + fabsf(si)) - halfL;
    float wx = fmaxf(0.0f, fabsf(x) + h);
    float wy = fmaxf(0.0f, fabsf(y) + h);
    return wx * wx + wy * wy;
}

__device__ __forceinline__ int sa_pick_rotated_lane(unsigned int mask, int rot) {
    unsigned int mrot = (rot == 0) ? mask : ((mask >> rot) | (mask << (32 - rot)));
    int bit = __ffs(mrot) - 1;
    return (bit + rot) & 31;
}

__device__ __forceinline__ int sa_cell_of(float x, float y, float origin, float inv_cw) {
    int cx = (int)floorf((x - origin) * inv_cw);
    int cy = (int)floorf((y - origin) * inv_cw);
    cx = (cx < 0) ? 0 : ((cx > 15) ? 15 : cx);
    cy = (cy < 0) ? 0 : ((cy > 15) ? 15 : cy);
    return (cy << 4) | cx;
}

#define SA_MAX_SLOT 10

__device__ __forceinline__ int sa_prep_3x3_compact(
    const unsigned char* __restrict__ cell_cnt,
    short* __restrict__ s_nbc,
    unsigned char* __restrict__ s_pref,
    int cid, int lane)
{
    __syncwarp();
    int cnt = 0;
    if (lane < 9) {
        int rx = (cid & 15) + ((lane == 0 || lane == 3 || lane == 6) ? -1 : ((lane == 2 || lane == 5 || lane == 8) ? 1 : 0));
        int ry = (cid >> 4) + ((lane < 3) ? -1 : ((lane >= 6) ? 1 : 0));
        if ((unsigned)rx < 16u && (unsigned)ry < 16u) {
            int c_id = (ry << 4) | rx;
            cnt = (int)cell_cnt[c_id];
            s_nbc[lane] = (short)c_id;
        } else {
            s_nbc[lane] = -1;
        }
    }
    int p = cnt;
    int t;
    t = __shfl_up_sync(0xffffffff, p, 1); if (lane >= 1) p += t;
    t = __shfl_up_sync(0xffffffff, p, 2); if (lane >= 2) p += t;
    t = __shfl_up_sync(0xffffffff, p, 4); if (lane >= 4) p += t;
    t = __shfl_up_sync(0xffffffff, p, 8); if (lane >= 8) p += t;
    if (lane < 9) s_pref[lane] = (unsigned char)p;
    int tot = __shfl_sync(0xffffffff, p, 8);
    __syncwarp();
    return tot;
}

__device__ __forceinline__ int sa_lookup_j(
    const short (* __restrict__ cell_sq)[SA_MAX_SLOT],
    const short* __restrict__ s_nbc,
    const unsigned char* __restrict__ s_pref,
    int s)
{
    int p0 = (int)s_pref[0], p1 = (int)s_pref[1], p2 = (int)s_pref[2], p3 = (int)s_pref[3];
    int p4 = (int)s_pref[4], p5 = (int)s_pref[5], p6 = (int)s_pref[6], p7 = (int)s_pref[7];
    int k = (s >= p0) + (s >= p1) + (s >= p2) + (s >= p3)
          + (s >= p4) + (s >= p5) + (s >= p6) + (s >= p7);
    int sl = s - (k > 0 ? (int)s_pref[k - 1] : 0);
    return (int)cell_sq[(int)s_nbc[k]][sl];
}

__device__ __forceinline__ float sa_scan_3x3(
    const float4* __restrict__ pose,
    const short (* __restrict__ cell_sq)[SA_MAX_SLOT],
    const unsigned char* __restrict__ cell_cnt,
    short* __restrict__ s_nbc,
    unsigned char* __restrict__ s_pref,
    int cid, float x, float y, float co, float si,
    int ex0, int ex1, int lane)
{
    int tot = sa_prep_3x3_compact(cell_cnt, s_nbc, s_pref, cid, lane);
    float acc = 0.0f;
    for (int s = lane; s < tot; s += 32) {
        int j = sa_lookup_j(cell_sq, s_nbc, s_pref, s);
        if (j != ex0 && j != ex1) {
            float4 q = pose[j];
            float dx = x - q.x, dy = y - q.y;
            if (dx * dx + dy * dy < 2.0001f) {
                acc += sa_pair_pen(dx, dy, co, si, q.z, q.w);
            }
        }
    }
    return acc;
}

__device__ __forceinline__ float sa_scan_3x3_diff_samecell(
    const float4* __restrict__ pose,
    const short (* __restrict__ cell_sq)[SA_MAX_SLOT],
    const unsigned char* __restrict__ cell_cnt,
    short* __restrict__ s_nbc,
    unsigned char* __restrict__ s_pref,
    int cid,
    float ox, float oy, float oc, float os,
    float nx, float ny, float nc, float ns,
    int idx, int lane)
{
    int tot = sa_prep_3x3_compact(cell_cnt, s_nbc, s_pref, cid, lane);
    float acc = 0.0f;
    for (int s = lane; s < tot; s += 32) {
        int j = sa_lookup_j(cell_sq, s_nbc, s_pref, s);
        if (j != idx) {
            float4 q = pose[j];
            float dx0 = ox - q.x, dy0 = oy - q.y;
            if (dx0 * dx0 + dy0 * dy0 < 2.0001f) {
                acc -= sa_pair_pen(dx0, dy0, oc, os, q.z, q.w);
            }
            float dx1 = nx - q.x, dy1 = ny - q.y;
            if (dx1 * dx1 + dy1 * dy1 < 2.0001f) {
                acc += sa_pair_pen(dx1, dy1, nc, ns, q.z, q.w);
            }
        }
    }
    return acc;
}

__device__ __forceinline__ float sa_scan_3x3_exgrp(
    const float4* __restrict__ pose,
    const short (* __restrict__ cell_sq)[SA_MAX_SLOT],
    const unsigned char* __restrict__ cell_cnt,
    short* __restrict__ s_nbc,
    unsigned char* __restrict__ s_pref,
    int cid, float x, float y, float co, float si,
    const short* __restrict__ s_grp, int K, int lane)
{
    int tot = sa_prep_3x3_compact(cell_cnt, s_nbc, s_pref, cid, lane);
    float acc = 0.0f;
    for (int s = lane; s < tot; s += 32) {
        int j = sa_lookup_j(cell_sq, s_nbc, s_pref, s);
        bool in_g = false;
        for (int m = 0; m < K; ++m) {
            if (j == (int)s_grp[m]) { in_g = true; break; }
        }
        if (!in_g) {
            float4 q = pose[j];
            float dx = x - q.x, dy = y - q.y;
            if (dx * dx + dy * dy < 2.0001f) {
                acc += sa_pair_pen(dx, dy, co, si, q.z, q.w);
            }
        }
    }
    return acc;
}

__device__ __forceinline__ void sa_move_cell(
    int sq, int c_old, int c_new,
    short (*cell_sq)[SA_MAX_SLOT], unsigned char* cell_cnt,
    unsigned char* sq_cell, unsigned char* sq_slot)
{
    if (c_old == c_new) return;
    int sl = (int)sq_slot[sq];
    int last_idx = (int)cell_cnt[c_old] - 1;
    if (sl != last_idx) {
        short moved = cell_sq[c_old][last_idx];
        cell_sq[c_old][sl] = moved;
        sq_slot[(int)moved] = (unsigned char)sl;
    }
    cell_cnt[c_old] = (unsigned char)last_idx;
    int new_sl = (int)cell_cnt[c_new];
    cell_sq[c_new][new_sl] = (short)sq;
    cell_cnt[c_new] = (unsigned char)(new_sl + 1);
    sq_cell[sq] = (unsigned char)c_new;
    sq_slot[sq] = (unsigned char)new_sl;
}

extern "C" __global__ void __launch_bounds__(32) relax_sa_warp(
    float4* __restrict__ positions,
    const float* __restrict__ l_start_arr,
    const float* __restrict__ l_end_arr,
    const float* __restrict__ t_start_arr,
    const float* __restrict__ t_end_arr,
    const float* __restrict__ dom_ang_arr,
    const float* __restrict__ seam_bias_arr,
    const int* __restrict__ seam_ids,
    const int n_seam,
    const unsigned int* __restrict__ seeds,
    float* __restrict__ angs_buf,
    float* __restrict__ out_energy,
    const int n,
    const int n_steps)
{
    // Dynamic shared memory (<= 23.0 KB even at n=1000 -> 4 blocks/SM = 264 concurrent warps on SM_89!)
    const int lane = threadIdx.x;
    const int b = blockIdx.x;
    const int base = b * n;

    extern __shared__ unsigned char smem[];
    float4* pose = (float4*)smem;
    float4* s_newp = pose + n;
    float* s_newa = (float*)(s_newp + 6);
    int* s_newc = (int*)(s_newa + 6);
    short (*cell_sq)[SA_MAX_SLOT] = (short (*)[SA_MAX_SLOT])(s_newc + 6);
    short* s_nbc = (short*)(cell_sq + 256);
    short* s_grp = s_nbc + 10;
    unsigned char* cell_cnt = (unsigned char*)(s_grp + 6);
    unsigned char* sq_cell = cell_cnt + 256;
    unsigned char* sq_slot = sq_cell + n;
    unsigned char* s_pref = sq_slot + n;
    float* angs = angs_buf + base;

    const float halfL0 = l_start_arr[b] * 0.5f;
    const float halfL1 = l_end_arr[b] * 0.5f;
    const float T0 = t_start_arr[b];
    const float T1 = t_end_arr[b];
    const float th_dom = dom_ang_arr[b];
    const float sbias = seam_bias_arr[b];
    const float log_ratio = logf(fmaxf(1e-12f, T1 / fmaxf(1e-12f, T0)));
    const float inv_steps = 1.0f / (float)n_steps;

    const float halfG = fmaxf(halfL0, halfL1) + 0.30f;
    const float cell_w = fmaxf(1.425f, (2.0f * halfG) * (1.0f / 16.0f));
    const float inv_cw = 1.0f / cell_w;
    const float origin = -8.0f * cell_w;

    for (int i = lane; i < 256; i += 32) {
        cell_cnt[i] = 0;
    }
    for (int i = lane; i < n; i += 32) {
        float4 p = positions[base + i];
        float s, co;
        sincosf(p.z, &s, &co);
        pose[i] = make_float4(p.x, p.y, co, s);
        angs[i] = p.z;
    }
    __syncwarp();

    int grid_ok = 1;
    if (lane == 0) {
        for (int i = 0; i < n; ++i) {
            int cid = sa_cell_of(pose[i].x, pose[i].y, origin, inv_cw);
            int cnt = (int)cell_cnt[cid];
            if (cnt >= SA_MAX_SLOT) {
                grid_ok = 0;
                break;
            }
            cell_sq[cid][cnt] = (short)i;
            cell_cnt[cid] = (unsigned char)(cnt + 1);
            sq_cell[i] = (unsigned char)cid;
            sq_slot[i] = (unsigned char)cnt;
        }
    }
    grid_ok = __shfl_sync(0xffffffff, grid_ok, 0);

    unsigned int rng = seeds[b] ^ (b * 747796405u + 2891336453u);
    if (rng == 0u) rng = 123456789u;

    float T = T0;
    float t_scale = 1.0f;
    float halfL = halfL0;
    int allow_rot4 = 1;
    const int rot4_start = (gridDim.x * 3) >> 2;

    for (int st = 0; st < n_steps; ++st) {
        if ((st & 63) == 0) {
            float frac = (float)st * inv_steps;
            T = T0 * expf(log_ratio * frac);
            t_scale = powf(fmaxf(1e-9f, T / fmaxf(1e-9f, T0)), 0.30f);
            allow_rot4 = (frac < 0.65f) ? 1 : 0;
            if (frac < 0.20f) {
                halfL = halfL0;
            } else if (frac < 0.80f) {
                float p_r = (frac - 0.20f) * (1.0f / 0.60f);
                float s_p = 0.5f - 0.5f * cosf(3.14159265f * p_r);
                halfL = halfL0 + (halfL1 - halfL0) * s_p;
            } else {
                halfL = halfL1;
            }
        }

        int idx = 0;
        int move_kind = 0;
        int rot = 0;
        float ox = 0.0f, oy = 0.0f, oc = 1.0f, os = 0.0f, oa = 0.0f;
        float u_acc = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f;
        int sub_mode = 0;

        if (lane == 0) {
            if (n_seam > 0 && sa_rand_u01(rng) < sbias) {
                idx = seam_ids[(int)(sa_xorshift32(rng) % (unsigned int)n_seam)];
            } else {
                idx = (int)(sa_xorshift32(rng) % (unsigned int)n);
            }
            float4 cur = pose[idx];
            ox = cur.x; oy = cur.y; oc = cur.z; os = cur.w;
            oa = angs[idx];
            float move_r = sa_rand_u01(rng);
            rot = (int)(sa_xorshift32(rng) & 31u);
            r1 = sa_rand_u01(rng) * 2.0f - 1.0f;
            r2 = sa_rand_u01(rng) * 2.0f - 1.0f;
            r3 = sa_rand_u01(rng) * 2.0f - 1.0f;
            u_acc = sa_rand_u01(rng);
            if (move_r < 0.54f) move_kind = 0;
            else if (move_r < 0.70f) move_kind = 1;
            else if (move_r < 0.77f) move_kind = 2;
            else if (move_r < 0.82f) move_kind = 3;
            else if (move_r < 0.94f || !(grid_ok && allow_rot4 && (b >= rot4_start))) {
                move_kind = 4;
                r4 = sa_rand_u01(rng) * 2.0f - 1.0f;
                r5 = sa_rand_u01(rng) * 2.0f - 1.0f;
                r6 = sa_rand_u01(rng) * 2.0f - 1.0f;
                sub_mode = (int)(sa_xorshift32(rng) % 10u);
            } else {
                move_kind = 5;
                sub_mode = (int)(sa_xorshift32(rng) % 10u);
            }
        }

        idx = __shfl_sync(0xffffffff, idx, 0);
        move_kind = __shfl_sync(0xffffffff, move_kind, 0);
        rot = __shfl_sync(0xffffffff, rot, 0);
        ox = __shfl_sync(0xffffffff, ox, 0);
        oy = __shfl_sync(0xffffffff, oy, 0);
        oc = __shfl_sync(0xffffffff, oc, 0);
        os = __shfl_sync(0xffffffff, os, 0);
        oa = __shfl_sync(0xffffffff, oa, 0);

        if (move_kind == 5) {
            int K = 0;
            int valid = 0;
            if (lane == 0) {
                int c0 = (int)sq_cell[idx];
                int cx0 = c0 & 15, cy0 = c0 >> 4;
                s_grp[0] = (short)idx;
                K = 1;
                int xlo = max(0, cx0 - 1), xhi = min(15, cx0 + 1);
                int ylo = max(0, cy0 - 1), yhi = min(15, cy0 + 1);
                int best_j[3] = {-1, -1, -1};
                float best_d2[3] = {2.75f, 2.75f, 2.75f};
                for (int cy = ylo; cy <= yhi; ++cy) {
                    for (int cx = xlo; cx <= xhi; ++cx) {
                        int cid = (cy << 4) | cx;
                        int cnt = (int)cell_cnt[cid];
                        for (int sl = 0; sl < cnt; ++sl) {
                            int j = (int)cell_sq[cid][sl];
                            if (j == idx) continue;
                            float4 q = pose[j];
                            float d2 = (q.x - ox) * (q.x - ox) + (q.y - oy) * (q.y - oy);
                            if (d2 < best_d2[2]) {
                                if (d2 < best_d2[0]) {
                                    best_d2[2] = best_d2[1]; best_j[2] = best_j[1];
                                    best_d2[1] = best_d2[0]; best_j[1] = best_j[0];
                                    best_d2[0] = d2; best_j[0] = j;
                                } else if (d2 < best_d2[1]) {
                                    best_d2[2] = best_d2[1]; best_j[2] = best_j[1];
                                    best_d2[1] = d2; best_j[1] = j;
                                } else {
                                    best_d2[2] = d2; best_j[2] = j;
                                }
                            }
                        }
                    }
                }
                for (int t = 0; t < 3; ++t) {
                    if (best_j[t] >= 0) s_grp[K++] = (short)best_j[t];
                }
                if (K >= 3) {
                    float mx = 0.0f, my = 0.0f;
                    for (int m = 0; m < K; ++m) {
                        float4 pg = pose[(int)s_grp[m]];
                        mx += pg.x; my += pg.y;
                    }
                    float invK = 1.0f / (float)K;
                    mx *= invK; my *= invK;
                    float dth;
                    if (sub_mode < 5) {
                        int em = (int)(sa_xorshift32(rng) & 3u);
                        float tgt = (em == 0) ? 0.0f : ((em == 1) ? th_dom : ((em == 2) ? -th_dom : 0.78539816f));
                        dth = (tgt - oa) + r3 * (0.015f + 0.07f * t_scale);
                    } else {
                        dth = r3 * (0.008f + 0.24f * t_scale);
                    }
                    float cr, sr;
                    sincosf(dth, &sr, &cr);
                    float gx = r1 * (0.004f + 0.14f * t_scale);
                    float gy = r2 * (0.004f + 0.14f * t_scale);
                    float lim = halfL - 0.44f;
                    valid = 1;
                    for (int m = 0; m < K; ++m) {
                        int g = (int)s_grp[m];
                        float4 pg = pose[g];
                        float rx = pg.x - mx, ry = pg.y - my;
                        float nx = mx + gx + rx * cr - ry * sr;
                        float ny = my + gy + rx * sr + ry * cr;
                        if (nx < -lim || nx > lim || ny < -lim || ny > lim) { valid = 0; break; }
                        int cn = sa_cell_of(nx, ny, origin, inv_cw);
                        if (cn != (int)sq_cell[g] && ((int)cell_cnt[cn] + K > SA_MAX_SLOT)) { valid = 0; break; }
                        float na = angs[g] + dth;
                        float ns, nc;
                        sincosf(na, &ns, &nc);
                        s_newp[m] = make_float4(nx, ny, nc, ns);
                        s_newa[m] = na;
                        s_newc[m] = cn;
                    }
                }
            }
            __syncwarp();
            K = __shfl_sync(0xffffffff, K, 0);
            valid = __shfl_sync(0xffffffff, valid, 0);
            if (valid) {
                float de_loc = 0.0f;
                for (int m = 0; m < K; ++m) {
                    int g = (int)s_grp[m];
                    float4 po = pose[g];
                    float4 pn = s_newp[m];
                    int co_m = (int)sq_cell[g];
                    int cn_m = s_newc[m];
                    de_loc -= sa_scan_3x3_exgrp(pose, cell_sq, cell_cnt, s_nbc, s_pref, co_m, po.x, po.y, po.z, po.w, s_grp, K, lane);
                    de_loc += sa_scan_3x3_exgrp(pose, cell_sq, cell_cnt, s_nbc, s_pref, cn_m, pn.x, pn.y, pn.z, pn.w, s_grp, K, lane);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    de_loc += __shfl_down_sync(0xffffffff, de_loc, off);
                }
                if (lane == 0) {
                    float dw = 0.0f;
                    for (int m = 0; m < K; ++m) {
                        int g = (int)s_grp[m];
                        float4 po = pose[g];
                        float4 pn = s_newp[m];
                        dw += sa_wall_pen(pn.x, pn.y, pn.z, pn.w, halfL) - sa_wall_pen(po.x, po.y, po.z, po.w, halfL);
                    }
                    float dE = de_loc + dw;
                    if (dE <= 0.0f || (T > 1e-12f && dE < 18.0f * T && u_acc < expf(-dE / T))) {
                        for (int m = 0; m < K; ++m) {
                            int g = (int)s_grp[m];
                            int co_m = (int)sq_cell[g];
                            int cn_m = s_newc[m];
                            pose[g] = s_newp[m];
                            angs[g] = s_newa[m];
                            sa_move_cell(g, co_m, cn_m, cell_sq, cell_cnt, sq_cell, sq_slot);
                        }
                    }
                }
                __syncwarp();
                continue;
            }
            move_kind = 0;
        }

        int nbr_j = -1;
        if (move_kind == 1 || move_kind == 4) {
            int my_diff = -1;
            int my_any = -1;
            float my_best_d2 = 2.35f;
            if (grid_ok) {
                int tot = sa_prep_3x3_compact(cell_cnt, s_nbc, s_pref, (int)sq_cell[idx], lane);
                for (int s = lane; s < tot; s += 32) {
                    int j = sa_lookup_j(cell_sq, s_nbc, s_pref, s);
                    if (j == idx) continue;
                    float4 q = pose[j];
                    float dx = ox - q.x, dy = oy - q.y;
                    float d2 = dx * dx + dy * dy;
                    if (d2 < my_best_d2) {
                        if (fabsf(angs[j] - oa) > 0.06f) my_diff = j;
                        my_any = j;
                        if (move_kind == 4) my_best_d2 = d2;
                    }
                }
            } else {
                for (int j = lane; j < n; j += 32) {
                    if (j == idx) continue;
                    float4 q = pose[j];
                    float dx = ox - q.x, dy = oy - q.y;
                    float d2 = dx * dx + dy * dy;
                    if (d2 < my_best_d2) {
                        if (fabsf(angs[j] - oa) > 0.06f) my_diff = j;
                        my_any = j;
                        if (move_kind == 4) my_best_d2 = d2;
                    }
                }
            }
            unsigned int m_diff = __ballot_sync(0xffffffff, my_diff >= 0);
            if (m_diff != 0u) {
                int w = sa_pick_rotated_lane(m_diff, rot);
                nbr_j = __shfl_sync(0xffffffff, my_diff, w);
            } else {
                unsigned int m_any = __ballot_sync(0xffffffff, my_any >= 0);
                if (m_any != 0u) {
                    int w = sa_pick_rotated_lane(m_any, rot);
                    nbr_j = __shfl_sync(0xffffffff, my_any, w);
                }
            }
        }

        if (move_kind == 4 && nbr_j >= 0) {
            float nx1 = 0.0f, ny1 = 0.0f, na1 = 0.0f, nc1 = 1.0f, ns1 = 0.0f;
            float ox2 = 0.0f, oy2 = 0.0f, oc2 = 1.0f, os2 = 0.0f, oa2 = 0.0f;
            float nx2 = 0.0f, ny2 = 0.0f, na2 = 0.0f, nc2 = 1.0f, ns2 = 0.0f;
            int c1_old = 0, c1_new = 0, c2_old = 0, c2_new = 0, ok_cap = 1;

            if (lane == 0) {
                float4 c2 = pose[nbr_j];
                ox2 = c2.x; oy2 = c2.y; oc2 = c2.z; os2 = c2.w;
                oa2 = angs[nbr_j];
                float s_xy = 0.0020f + 0.24f * t_scale;
                float s_a  = 0.0040f + 0.14f * t_scale;
                if (sub_mode < 4) {
                    na1 = oa2 + r3 * s_a;
                    na2 = oa  + r6 * s_a;
                    nx1 = ox  + r1 * s_xy; ny1 = oy  + r2 * s_xy;
                    nx2 = ox2 + r4 * s_xy; ny2 = oy2 + r5 * s_xy;
                } else if (sub_mode < 7) {
                    int m = (int)(sa_xorshift32(rng) & 3u);
                    float tgt = (m == 0) ? 0.0f : ((m == 1) ? th_dom : ((m == 2) ? -th_dom : oa2));
                    na1 = tgt + r3 * s_a; na2 = tgt + r6 * s_a;
                    nx1 = ox  + r1 * s_xy; ny1 = oy  + r2 * s_xy;
                    nx2 = ox2 + r4 * s_xy; ny2 = oy2 + r5 * s_xy;
                } else {
                    float gx = r1 * (0.002f + 0.28f * t_scale);
                    float gy = r2 * (0.002f + 0.28f * t_scale);
                    float da = r3 * (0.003f + 0.18f * t_scale);
                    nx1 = ox  + gx + r4 * 0.03f * t_scale; ny1 = oy  + gy + r5 * 0.03f * t_scale;
                    nx2 = ox2 + gx - r4 * 0.03f * t_scale; ny2 = oy2 + gy - r5 * 0.03f * t_scale;
                    na1 = oa  + da; na2 = oa2 + da + r6 * 0.04f * t_scale;
                }
                float lim = halfL - 0.44f;
                nx1 = fminf(lim, fmaxf(-lim, nx1)); ny1 = fminf(lim, fmaxf(-lim, ny1));
                nx2 = fminf(lim, fmaxf(-lim, nx2)); ny2 = fminf(lim, fmaxf(-lim, ny2));
                sincosf(na1, &ns1, &nc1);
                sincosf(na2, &ns2, &nc2);
                if (grid_ok) {
                    c1_old = (int)sq_cell[idx];   c1_new = sa_cell_of(nx1, ny1, origin, inv_cw);
                    c2_old = (int)sq_cell[nbr_j]; c2_new = sa_cell_of(nx2, ny2, origin, inv_cw);
                    if ((c1_new != c1_old && cell_cnt[c1_new] >= SA_MAX_SLOT - 1) || (c2_new != c2_old && cell_cnt[c2_new] >= SA_MAX_SLOT - 1)) {
                        ok_cap = 0;
                    }
                }
            }
            ok_cap = __shfl_sync(0xffffffff, ok_cap, 0);
            if (!ok_cap) continue;

            ox2 = __shfl_sync(0xffffffff, ox2, 0); oy2 = __shfl_sync(0xffffffff, oy2, 0);
            oc2 = __shfl_sync(0xffffffff, oc2, 0); os2 = __shfl_sync(0xffffffff, os2, 0);
            nx1 = __shfl_sync(0xffffffff, nx1, 0); ny1 = __shfl_sync(0xffffffff, ny1, 0);
            nc1 = __shfl_sync(0xffffffff, nc1, 0); ns1 = __shfl_sync(0xffffffff, ns1, 0);
            nx2 = __shfl_sync(0xffffffff, nx2, 0); ny2 = __shfl_sync(0xffffffff, ny2, 0);
            nc2 = __shfl_sync(0xffffffff, nc2, 0); ns2 = __shfl_sync(0xffffffff, ns2, 0);
            c1_old = __shfl_sync(0xffffffff, c1_old, 0); c1_new = __shfl_sync(0xffffffff, c1_new, 0);
            c2_old = __shfl_sync(0xffffffff, c2_old, 0); c2_new = __shfl_sync(0xffffffff, c2_new, 0);

            float de_loc = 0.0f;
            if (grid_ok) {
                if (c1_old == c1_new) {
                    int tot = sa_prep_3x3_compact(cell_cnt, s_nbc, s_pref, c1_old, lane);
                    for (int s = lane; s < tot; s += 32) {
                        int j = sa_lookup_j(cell_sq, s_nbc, s_pref, s);
                        if (j != idx && j != nbr_j) {
                            float4 q = pose[j];
                            float dx0 = ox - q.x, dy0 = oy - q.y;
                            if (dx0 * dx0 + dy0 * dy0 < 2.0001f) de_loc -= sa_pair_pen(dx0, dy0, oc, os, q.z, q.w);
                            float dx1 = nx1 - q.x, dy1 = ny1 - q.y;
                            if (dx1 * dx1 + dy1 * dy1 < 2.0001f) de_loc += sa_pair_pen(dx1, dy1, nc1, ns1, q.z, q.w);
                        }
                    }
                } else {
                    de_loc -= sa_scan_3x3(pose, cell_sq, cell_cnt, s_nbc, s_pref, c1_old, ox, oy, oc, os, idx, nbr_j, lane);
                    de_loc += sa_scan_3x3(pose, cell_sq, cell_cnt, s_nbc, s_pref, c1_new, nx1, ny1, nc1, ns1, idx, nbr_j, lane);
                }
                if (c2_old == c2_new) {
                    int tot = sa_prep_3x3_compact(cell_cnt, s_nbc, s_pref, c2_old, lane);
                    for (int s = lane; s < tot; s += 32) {
                        int j = sa_lookup_j(cell_sq, s_nbc, s_pref, s);
                        if (j != idx && j != nbr_j) {
                            float4 q = pose[j];
                            float dx0 = ox2 - q.x, dy0 = oy2 - q.y;
                            if (dx0 * dx0 + dy0 * dy0 < 2.0001f) de_loc -= sa_pair_pen(dx0, dy0, oc2, os2, q.z, q.w);
                            float dx1 = nx2 - q.x, dy1 = ny2 - q.y;
                            if (dx1 * dx1 + dy1 * dy1 < 2.0001f) de_loc += sa_pair_pen(dx1, dy1, nc2, ns2, q.z, q.w);
                        }
                    }
                } else {
                    de_loc -= sa_scan_3x3(pose, cell_sq, cell_cnt, s_nbc, s_pref, c2_old, ox2, oy2, oc2, os2, idx, nbr_j, lane);
                    de_loc += sa_scan_3x3(pose, cell_sq, cell_cnt, s_nbc, s_pref, c2_new, nx2, ny2, nc2, ns2, idx, nbr_j, lane);
                }
            } else {
                for (int j = lane; j < n; j += 32) {
                    if (j == idx || j == nbr_j) continue;
                    float4 q = pose[j];
                    float dx = ox - q.x, dy = oy - q.y;
                    if (dx * dx + dy * dy < 2.0001f) de_loc -= sa_pair_pen(dx, dy, oc, os, q.z, q.w);
                    dx = nx1 - q.x; dy = ny1 - q.y;
                    if (dx * dx + dy * dy < 2.0001f) de_loc += sa_pair_pen(dx, dy, nc1, ns1, q.z, q.w);
                    dx = ox2 - q.x; dy = oy2 - q.y;
                    if (dx * dx + dy * dy < 2.0001f) de_loc -= sa_pair_pen(dx, dy, oc2, os2, q.z, q.w);
                    dx = nx2 - q.x; dy = ny2 - q.y;
                    if (dx * dx + dy * dy < 2.0001f) de_loc += sa_pair_pen(dx, dy, nc2, ns2, q.z, q.w);
                }
            }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                de_loc += __shfl_down_sync(0xffffffff, de_loc, off);
            }

            if (lane == 0) {
                float d_pair = 0.0f;
                float dx0 = ox - ox2, dy0 = oy - oy2;
                if (dx0 * dx0 + dy0 * dy0 < 2.0001f) d_pair -= sa_pair_pen(dx0, dy0, oc, os, oc2, os2);
                float dx1 = nx1 - nx2, dy1 = ny1 - ny2;
                if (dx1 * dx1 + dy1 * dy1 < 2.0001f) d_pair += sa_pair_pen(dx1, dy1, nc1, ns1, nc2, ns2);
                float dw = (sa_wall_pen(nx1, ny1, nc1, ns1, halfL) - sa_wall_pen(ox, oy, oc, os, halfL))
                         + (sa_wall_pen(nx2, ny2, nc2, ns2, halfL) - sa_wall_pen(ox2, oy2, oc2, os2, halfL));
                float dE = de_loc + d_pair + dw;
                if (dE <= 0.0f || (T > 1e-12f && dE < 18.0f * T && u_acc < expf(-dE / T))) {
                    pose[idx] = make_float4(nx1, ny1, nc1, ns1);
                    angs[idx] = na1;
                    pose[nbr_j] = make_float4(nx2, ny2, nc2, ns2);
                    angs[nbr_j] = na2;
                    if (grid_ok) {
                        sa_move_cell(idx, c1_old, c1_new, cell_sq, cell_cnt, sq_cell, sq_slot);
                        sa_move_cell(nbr_j, c2_old, c2_new, cell_sq, cell_cnt, sq_cell, sq_slot);
                    }
                }
            }
            __syncwarp();
        } else {
            float nx = 0.0f, ny = 0.0f, na = 0.0f, nc = 1.0f, ns = 0.0f;
            int c_old = 0, c_new = 0, ok_cap = 1;
            if (lane == 0) {
                float t_sqrt = sqrtf(fmaxf(T, 1e-12f));
                float s_xy = fminf(0.42f, fmaxf(2.0e-5f, 3.2f * t_sqrt));
                float s_a  = fminf(0.55f, fmaxf(4.0e-5f, 4.8f * t_sqrt));
                if (move_kind == 0 || move_kind == 4) {
                    nx = ox + r1 * s_xy; ny = oy + r2 * s_xy; na = oa + r3 * s_a;
                } else if (move_kind == 1 && nbr_j >= 0) {
                    na = angs[nbr_j] + r3 * (0.02f + 0.10f * t_scale);
                    nx = ox + r1 * (0.06f + 0.28f * t_scale);
                    ny = oy + r2 * (0.06f + 0.28f * t_scale);
                } else if (move_kind == 2 || move_kind == 1) {
                    int mode = (int)(sa_xorshift32(rng) % 5u);
                    if (mode == 0) na = 0.0f;
                    else if (mode == 1) na = th_dom;
                    else if (mode == 2) na = -th_dom;
                    else if (mode == 3) na = -oa;
                    else na = 0.78539816f;
                    na += r3 * (0.03f + 0.12f * t_scale);
                    nx = ox + r1 * (0.07f + 0.30f * t_scale);
                    ny = oy + r2 * (0.07f + 0.30f * t_scale);
                } else {
                    float hop = 0.35f + 1.05f * t_scale;
                    nx = ox + r1 * hop; ny = oy + r2 * hop;
                    na = (r3 < 0.0f) ? oa : ((r3 < 0.35f) ? 0.0f : ((r3 < 0.68f) ? th_dom : -th_dom));
                }
                float lim = halfL - 0.44f;
                nx = fminf(lim, fmaxf(-lim, nx));
                ny = fminf(lim, fmaxf(-lim, ny));
                sincosf(na, &ns, &nc);
                if (grid_ok) {
                    c_old = (int)sq_cell[idx];
                    c_new = sa_cell_of(nx, ny, origin, inv_cw);
                    if (c_new != c_old && cell_cnt[c_new] >= SA_MAX_SLOT) ok_cap = 0;
                }
            }
            ok_cap = __shfl_sync(0xffffffff, ok_cap, 0);
            if (!ok_cap) continue;

            nx = __shfl_sync(0xffffffff, nx, 0); ny = __shfl_sync(0xffffffff, ny, 0);
            nc = __shfl_sync(0xffffffff, nc, 0); ns = __shfl_sync(0xffffffff, ns, 0);
            c_old = __shfl_sync(0xffffffff, c_old, 0); c_new = __shfl_sync(0xffffffff, c_new, 0);

            float de_loc = 0.0f;
            if (grid_ok) {
                if (c_old == c_new) {
                    de_loc = sa_scan_3x3_diff_samecell(pose, cell_sq, cell_cnt, s_nbc, s_pref, c_old, ox, oy, oc, os, nx, ny, nc, ns, idx, lane);
                } else {
                    de_loc -= sa_scan_3x3(pose, cell_sq, cell_cnt, s_nbc, s_pref, c_old, ox, oy, oc, os, idx, -1, lane);
                    de_loc += sa_scan_3x3(pose, cell_sq, cell_cnt, s_nbc, s_pref, c_new, nx, ny, nc, ns, idx, -1, lane);
                }
            } else {
                for (int j = lane; j < n; j += 32) {
                    if (j == idx) continue;
                    float4 q = pose[j];
                    float dx0 = ox - q.x, dy0 = oy - q.y;
                    if (dx0 * dx0 + dy0 * dy0 < 2.0001f) de_loc -= sa_pair_pen(dx0, dy0, oc, os, q.z, q.w);
                    float dx1 = nx - q.x, dy1 = ny - q.y;
                    if (dx1 * dx1 + dy1 * dy1 < 2.0001f) de_loc += sa_pair_pen(dx1, dy1, nc, ns, q.z, q.w);
                }
            }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                de_loc += __shfl_down_sync(0xffffffff, de_loc, off);
            }

            if (lane == 0) {
                float dw = sa_wall_pen(nx, ny, nc, ns, halfL) - sa_wall_pen(ox, oy, oc, os, halfL);
                float dE = de_loc + dw;
                if (dE <= 0.0f || (T > 1e-12f && dE < 18.0f * T && u_acc < expf(-dE / T))) {
                    pose[idx] = make_float4(nx, ny, nc, ns);
                    angs[idx] = na;
                    if (grid_ok) sa_move_cell(idx, c_old, c_new, cell_sq, cell_cnt, sq_cell, sq_slot);
                }
            }
            __syncwarp();
        }
    }

    float tot_e = 0.0f;
    for (int i = lane; i < n; i += 32) {
        float4 pi = pose[i];
        tot_e += sa_wall_pen(pi.x, pi.y, pi.z, pi.w, halfL1);
        for (int j = i + 1; j < n; ++j) {
            float4 pj = pose[j];
            float dx = pi.x - pj.x, dy = pi.y - pj.y;
            if (dx * dx + dy * dy < 2.0001f) {
                tot_e += sa_pair_pen(dx, dy, pi.z, pi.w, pj.z, pj.w);
            }
        }
        positions[base + i] = make_float4(pi.x, pi.y, angs[i], 0.0f);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tot_e += __shfl_down_sync(0xffffffff, tot_e, off);
    }
    if (lane == 0) {
        out_energy[b] = tot_e;
    }
}
