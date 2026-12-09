/* fg_runtime.c -- position-independent C runtime injected into a clean PF_X
 * cave for Frame Generation (RDNA2 MCFG compute shader + adaptive pacing). */
#include "fg_runtime.h"
#include "fg_sched.h"

typedef int32_t  (*fn_reg_bufs2_t)(int32_t, int32_t, int32_t, const void *, int32_t, const void *, int32_t, void *);
typedef int32_t  (*fn_submit_flip_t)(int32_t, int32_t, int32_t, int64_t);
typedef int32_t  (*fn_get_flip_st_t)(int32_t, void *);
typedef int32_t  (*fn_set_flip_rate_t)(int32_t, int32_t);
typedef void    *(*fn_upscaler_exec_t)(void *, void *, void *);
typedef int32_t  (*fn_alloc_dmem_t)(int64_t, int64_t, uint64_t, uint64_t, int32_t, int64_t *);
typedef int32_t  (*fn_map_dmem_t)(void **, uint64_t, int32_t, int32_t, int64_t, uint64_t);
typedef uint64_t (*fn_dmem_size_t)(void);
typedef uint64_t (*fn_proc_time_us_t)(void);
typedef int32_t  (*fn_agc_compute_t)(uint32_t pipe_id, const void *submit_info);
typedef int32_t  (*fn_pth_create_t)(void **, const void *, void *(*)(void *), void *, const char *);
typedef int32_t  (*fn_usleep_t)(uint32_t);
typedef int32_t  (*fn_pad_read_state_t)(int32_t, void *);
typedef int32_t  (*fn_pad_read_t)(int32_t, void *, int32_t);

struct agc_submit_info {
    uint64_t cmd_va;
    uint32_t num_dwords;
    uint8_t  flags;
    uint8_t  pad[3];
};

#define STR_HELPER(x) #x
#define STR(x) STR_HELPER(x)

/* Idle poll backoff: 1.5 ms let a real flip (or a queued Smooth frame) wait up to
 * ~1.5 ms for the next poll, delaying FG dispatch/drain past the 1 ms budget at
 * 40->80. 500 us keeps p95 below 0.5 ms while still cutting idle wakeups by 60%
 * versus the old 200 us poll. Guarded at compile time to prevent regressions. */
#define FG_IDLE_BACKOFF_US 500u
_Static_assert(FG_IDLE_BACKOFF_US <= 500u, "fg_pace_thread idle backoff must stay <= 500 us");

__asm__(
    ".section .text.entry,\"ax\",@progbits\n"
    ".p2align 3\n"
    "fg_entry_table:\n"
    "  jmp fg_hook_reg_bufs2\n"
    "  .p2align 3\n"
    "  jmp fg_hook_submit_flip\n"
    "  .p2align 3\n"
    "  jmp fg_hook_taa2u_exec\n"
    "  .p2align 3\n"
    "  jmp fg_hook_pssr_exec\n"
    "  .p2align 3\n"
    "  jmp fg_hook_set_flip_rate\n"
    "  .p2align 3\n"
    "  jmp fg_hook_get_flip_status\n"
    "  .p2align 3\n"
    "  jmp fg_hook_pad_read_state\n"
    "  .p2align 3\n"
    "  jmp fg_hook_pad_read\n"
    "  .p2align 3\n"
    "  jmp fg_hook_submit_dcb\n"
    "  .p2align 3\n"
    "  jmp fg_hook_dcb_set_flip\n"
    "  .p2align 3\n"
    ".previous\n"
);

/* PS5 .text is execute-only (XOM): return eboot.bin's 64-bit map base via a
 * host-patched movabsq immediate without ever reading data from .text, so this
 * blob can execute from any 64-bit PF_X cave (e.g. a private app0 PRX tail). */
static __attribute__((noinline)) uintptr_t fg_base(void) {
    uintptr_t base;
    __asm__("movabsq $" FG_RT_BASE_MAGIC_ASM ", %0" : "=r"(base));
    return base;
}

static inline const struct fg_rt_syms *fg_syms(void) {
    return (const struct fg_rt_syms *)(fg_base() + (uint64_t)FG_RT_SYMS_RVA);
}

static inline struct fg_rt_ctx *fg_ctx(void) {
    return (struct fg_rt_ctx *)(fg_base() + (uint64_t)FG_RT_CTX_RVA);
}

static inline const volatile struct fg_rt_ctrl *fg_ctrl(void) {
    return (const volatile struct fg_rt_ctrl *)(fg_base() + (uint64_t)FG_RT_CTRL_RVA);
}

static __attribute__((noinline)) struct fg_pace_ctl *fg_sched(const struct fg_rt_ctx *c) {
    uint64_t va = __atomic_load_n(&c->fg_buf_va, __ATOMIC_ACQUIRE);
    return va ? (struct fg_pace_ctl *)(uintptr_t)(va + FG_SCRATCH_OFF + FG_SCHED_OFF) : (struct fg_pace_ctl *)0;
}

static __attribute__((noinline)) int valid_va(uint64_t va) {
    return (va - 0x100000ull) < 0x7ffffff00000ull && (va & 3ull) == 0ull;
}

static inline void emit_release_mem(volatile uint32_t *p, uint64_t addr, uint32_t val) {
    p[0] = 0xc0064900u; /* PKT3_RELEASE_MEM, count=6 (8 dwords) */
    p[1] = 0x06000528u; /* EOP_TS + TC_WB/INV (exact GTAVI MEC template) */
    p[2] = 0x20010000u; /* DATA_SEL=1 (32-bit imm), DST_SEL=mem */
    p[3] = (uint32_t)(addr & 0xffffffffu);
    p[4] = (uint32_t)(addr >> 32);
    p[5] = val;
    p[6] = 0u;
    p[7] = 0u;
}

static inline uint32_t target_frame_us(const struct fg_rt_syms *s, const struct fg_rt_ctx *c) {
    uint32_t g_us = *(const volatile uint32_t *)(uintptr_t)(s->base + FG_TARGET_FT_US_RVA);
    if (g_us > 0u && g_us <= 18000u)
        return 16667u; /* 60 FPS live target (do not clamp to 30 when rate==1 on 120 Hz) */
    if (g_us > 18000u && g_us <= 27000u)
        return 25000u; /* 40 -> 80 FPS */
    if (g_us > 27000u)
        return 33367u; /* 30 -> 60 FPS on 59.94/119.88 Hz HDMI */
    int32_t rate = __atomic_load_n(&c->game_flip_rate, __ATOMIC_RELAXED);
    if (rate == 1 || rate == 3)
        return 33367u;
    return 25000u;
}

static inline int32_t poll_fst(fn_get_flip_st_t fn, int32_t h, uint64_t st[16]) {
    int k;
    for (k = 0; k < 16; k++) st[k] = 0;
    return fn(h, st);
}

static inline void copy8(volatile uint32_t *dst, const volatile uint32_t *src) {
    int j;
    for (j = 0; j < 8; j++) dst[j] = src[j];
}

static inline void fill_swap_tsharp(volatile uint32_t *t, uint64_t va,
                                    uint32_t out_w, uint32_t out_h, uint32_t img_fmt) {
    uint32_t wm1 = out_w - 1u;
    uint32_t hm1 = out_h - 1u;
    t[0] = (uint32_t)(va >> 8);
    t[1] = img_fmt | ((wm1 & 3u) << 30) | (uint32_t)((va >> 40) & 0xffu);
    t[2] = ((wm1 >> 2) & 0xfffu) | ((hm1 & 0x3fffu) << 14);
    t[3] = 0x91b00facu; /* 2D, sw_mode=27, RGBA */
    t[4] = 0u;
    t[5] = 0x00700000u;
    t[6] = 0u;
    t[7] = 0u;
}

static void pace_game_frame(const struct fg_rt_syms *s, struct fg_rt_ctx *c, uint64_t *now_io) {
    uint64_t now = *now_io;
    uint32_t target_us = target_frame_us(s, c);
    if (!__atomic_load_n(&c->pace_started, __ATOMIC_ACQUIRE) ||
        c->pace_thr_rc != 0 || !c->last_exec_us ||
        !s->fn_usleep || !s->fn_proc_time_us || target_us <= 18000u)
        return;
    fn_usleep_t do_usleep = (fn_usleep_t)(uintptr_t)s->fn_usleep;
    fn_proc_time_us_t get_time = (fn_proc_time_us_t)(uintptr_t)s->fn_proc_time_us;
    uint64_t next_us = c->last_exec_us + (uint64_t)target_us;
    int32_t fr = __atomic_load_n(&c->game_flip_rate, __ATOMIC_RELAXED);
    if ((fr == 1 || fr == 3) && target_us > 28000u && c->fg_buf_va) {
        /* Pace 367 us ahead of 33.367 ms (59.94 Hz / 2) so usleep jitter never
         * misses the hardware VSync grid (avoids 16.7/25.0 ms VBlank-miss judder
         * every ~1.5 s while SetFlipRate(1)/60 Hz locks exact 16.683 ms flips). */
        next_us = c->last_exec_us + 33000ull;
        /* Self-correcting 60 Hz VBlank phase lock (both 60 Hz TV rate==1 and
         * 120 Hz hold2 rate==3): if a skip occurred, delay the next game frame
         * by +2 ms so out-of-phase boots and hitches walk back into pending==0. */
        volatile uint32_t *last_skips = (volatile uint32_t *)(uintptr_t)(c->fg_buf_va + FG_SCRATCH_OFF + FG_LAST_SKIPS_OFF);
        uint32_t cur_skips = __atomic_load_n(&c->fg_skip_cnt, __ATOMIC_RELAXED);
        if (cur_skips > *last_skips) {
            *last_skips = cur_skips;
            next_us += 2000ull;
        }
    }
    if (now >= next_us || (next_us - now) > 50000ull)
        return;
    while (now < next_us) {
        uint64_t rem = next_us - now;
        if (rem > 2000ull)
            do_usleep((uint32_t)(rem - 1500ull));
        else if (rem > 300ull)
            do_usleep(200u);
        else
            __asm__ volatile("pause" ::: "memory");
        now = get_time();
    }
    *now_io = now;
}

static uint32_t dispatch_fg_compute(const struct fg_rt_syms *s, struct fg_rt_ctx *c,
                                    struct fg_pace_ctl *sched, uint32_t curr_idx,
                                    uint32_t bidi_mode);

static __attribute__((noinline)) void smooth_pace_wait(fn_proc_time_us_t get_time, fn_usleep_t do_usleep,
                                                       struct fg_pace_ctl *sched, uint32_t q_head,
                                                       uint64_t t_end) {
    while (get_time() < t_end) {
        if (__atomic_load_n(&sched->held_flush, __ATOMIC_ACQUIRE) != 0u ||
            (__atomic_load_n(&sched->held_tail, __ATOMIC_ACQUIRE) - q_head) >= 3u)
            break;
        do_usleep(250u);
    }
}

static void *fg_pace_thread(void *arg) {
    const struct fg_rt_syms *s = fg_syms();
    struct fg_rt_ctx *c = fg_ctx();
    fn_usleep_t do_usleep = (fn_usleep_t)(uintptr_t)s->fn_usleep;
    fn_proc_time_us_t get_time = (fn_proc_time_us_t)(uintptr_t)s->fn_proc_time_us;
    fn_get_flip_st_t get_fst = (fn_get_flip_st_t)(uintptr_t)s->fn_get_flip_st;
    fn_submit_flip_t sub_flip = (fn_submit_flip_t)(uintptr_t)s->fn_submit_flip;
    volatile uint32_t *fence = (volatile uint32_t *)(uintptr_t)(c->fg_buf_va + FG_SCRATCH_OFF + FG_FENCE_OFF);
    struct fg_pace_ctl *sched = fg_sched(c);
    uint32_t last_rf = sched ? __atomic_load_n(&sched->real_flips, __ATOMIC_ACQUIRE) : 0u;
    uint32_t armed_stall = 0u;
    uint32_t idle_spins = 0u;
    uint64_t last_fg_flip_us = 0ull;
    uint64_t last_smooth_flip_us = 0ull;
    (void)arg;

    for (;;) {
        int32_t vo_h = __atomic_load_n(&c->vo_handle, __ATOMIC_RELAXED);
        /* Mode 2/3 (Smooth Bidirectional N-1 <-> N): zero-stall 4-slot FIFO consumer.
         * Drains held_q[head & 3] strictly in order without stalling GTA VI's render
         * thread during normal gameplay. */
        uint32_t q_head = sched ? __atomic_load_n(&sched->held_head, __ATOMIC_RELAXED) : 0u;
        uint32_t q_tail = sched ? __atomic_load_n(&sched->held_tail, __ATOMIC_ACQUIRE) : 0u;
        if (sched && q_head != q_tail && vo_h > 0) {
            idle_spins = 0u;
            volatile struct fg_held_slot *slot = &sched->held_q[q_head & 3u];
            if (__atomic_load_n(&slot->ready, __ATOMIC_ACQUIRE) == 0u &&
                __atomic_load_n(&sched->held_flush, __ATOMIC_ACQUIRE) == 0u) {
                /* Wait briefly for SubmitDcb to mark slot ready (~6 ms failsafe) */
                if (++armed_stall < 30u) {
                    do_usleep(200u);
                    continue;
                }
            }
            armed_stall = 0u;

            uint32_t cur_idx = slot->buf & 1u;
            uint32_t raw_mode = slot->mode;
            int      skip_fg = (raw_mode & 0x80000000u) != 0u;
            int32_t  fmode   = (int32_t)(raw_mode & 0x7fffffffu);
            int64_t  farg    = (int64_t)slot->arg;

            /* Wait until DCB #2 populates slot->eop_val AND GPU finishes rendering frame N
             * into swap[cur_idx] (*eop_p >= eval). Cap at 16 ms (4 ms if Pause/skip_fg). */
            int gpu_ready = 0;
            {
                uint32_t spins = 0u;
                while (spins++ < 80u) {
                    uint32_t eval = __atomic_load_n(&slot->eop_val, __ATOMIC_ACQUIRE);
                    uint64_t eva  = slot->eop_va;
                    if (eval != 0u && valid_va(eva)) {
                        const volatile uint32_t *eop_p = (const volatile uint32_t *)(uintptr_t)eva;
                        if ((int32_t)(*eop_p - eval) >= 0) {
                            gpu_ready = 1;
                            break;
                        }
                    }
                    if (spins >= 20u && (skip_fg || __atomic_load_n(&sched->held_flush, __ATOMIC_ACQUIRE) != 0u))
                        break;
                    do_usleep(200u);
                }
            }

            /* Only submit intermediate frame(s) into buf[2] for active 3D gameplay frames
             * when GPU finished frame N, queue is empty, and ring isn't backed up. */
            uint32_t base_frame_us = target_frame_us(s, c);
            int32_t flip_rate = __atomic_load_n(&c->game_flip_rate, __ATOMIC_RELAXED);
            int is_60hz = ((flip_rate == 1 || flip_rate == 3) && base_frame_us > 28000u);
            int passes = (!skip_fg && fg_ctrl()->fg_mode == 2u && !is_60hz) ? 2 : 1;
            uint32_t step_us = (passes == 2) ? (base_frame_us / 3u) : (base_frame_us >> 1);
            uint32_t pace_us = (step_us > 1200u) ? (step_us - 1200u) : step_us;
            int pass;
            if (!skip_fg) {
                /* Even metronome pacing: also honor half_dt after the previous real frame N-1
                 * so N-1 -> N-0.5 -> N are evenly spaced (12.5 ms / 12.5 ms at 40->80 FPS). */
                if (!is_60hz && last_smooth_flip_us != 0ull)
                    smooth_pace_wait(get_time, do_usleep, sched, q_head, last_smooth_flip_us + (uint64_t)pace_us);
                for (pass = 0; pass < passes; pass++) {
                    int fg_shown = 0;
                    uint32_t cur_q = 1u;
                    uint32_t flushing = __atomic_load_n(&sched->held_flush, __ATOMIC_ACQUIRE);
                    uint32_t backlog = __atomic_load_n(&sched->held_tail, __ATOMIC_ACQUIRE) - q_head;
                    if (gpu_ready && !flushing && backlog <= 2u) {
                        uint64_t st0[16];
                        if (poll_fst(get_fst, vo_h, st0) == 0)
                            cur_q = (uint32_t)(st0[6] >> 32);
                    }
                    if (gpu_ready && !flushing && backlog <= 2u && cur_q == 0u &&
                        fg_ctrl()->fg_paused == 0u &&
                        (__atomic_load_n(&c->reg_state, __ATOMIC_ACQUIRE) & FG_BUFFER_REGISTERED) &&
                        vo_h == __atomic_load_n(&c->vo_handle, __ATOMIC_RELAXED)) {
                        uint32_t bmode = (passes == 2) ? (uint32_t)(2 + pass) : 1u;
                        uint32_t seq = dispatch_fg_compute(s, c, sched, cur_idx, bmode);
                        if (seq != 0u) {
                            uint32_t spins = 0u;
                            while (*fence < seq && spins++ < 60u)
                                do_usleep(100u);
                            __atomic_store_n(&c->gpu_done_seq, *fence, __ATOMIC_RELAXED);
                            if (*fence >= seq) {
                                int64_t sub_off = (int64_t)(passes - pass);
                                int64_t fg_arg = (farg >= sub_off) ? (farg - sub_off) : 0;
                                int32_t rc1 = sub_flip(vo_h, 2, fmode, fg_arg);
                                __atomic_store_n(&c->test_flip_rc, rc1, __ATOMIC_RELAXED);
                                if (rc1 == 0) {
                                    __atomic_fetch_add(&c->fg_flip_cnt, 1u, __ATOMIC_RELAXED);
                                    last_smooth_flip_us = get_time();
                                    fg_shown = 1;
                                } else {
                                    __atomic_fetch_add(&sched->skip_rc, 1u, __ATOMIC_RELAXED);
                                }
                            } else {
                                __atomic_fetch_add(&sched->skip_fence, 1u, __ATOMIC_RELAXED);
                            }
                        }
                        if (!fg_shown)
                            __atomic_fetch_add(&c->fg_skip_cnt, 1u, __ATOMIC_RELAXED);
                    } else if (!flushing) {
                        __atomic_fetch_add(!gpu_ready ? &sched->skip_fence : &sched->skip_pend, 1u, __ATOMIC_RELAXED);
                        __atomic_fetch_add(&c->fg_skip_cnt, 1u, __ATOMIC_RELAXED);
                        break;
                    }

                    if (fg_shown && __atomic_load_n(&sched->held_flush, __ATOMIC_ACQUIRE) == 0u && !is_60hz)
                        smooth_pace_wait(get_time, do_usleep, sched, q_head, last_smooth_flip_us + (uint64_t)pace_us);
                }
            } else {
                last_smooth_flip_us = 0ull;
            }

            /* ALWAYS flip real frame N via CPU SubmitFlip (never mix back to GPU DCB flip!) */
            {
                uint32_t tries = 0u;
                int32_t rcn = sub_flip(vo_h, (int32_t)cur_idx, fmode, farg);
                while (rcn != 0 && tries++ < 400u) {
                    do_usleep(250u);
                    rcn = sub_flip(vo_h, (int32_t)cur_idx, fmode, farg);
                }
                if (rcn == 0 && !skip_fg)
                    last_smooth_flip_us = get_time();
            }
            __atomic_store_n(&sched->held_head, q_head + 1u, __ATOMIC_RELEASE);
            last_rf = __atomic_load_n(&sched->real_flips, __ATOMIC_ACQUIRE);
            continue;
        }
        armed_stall = 0u;

        uint32_t rf = sched ? __atomic_load_n(&sched->real_flips, __ATOMIC_ACQUIRE) : 0u;
        if (!sched || rf == last_rf || vo_h <= 0 || fg_ctrl()->fg_paused != 0u ||
            fg_ctrl()->fg_mode != 0u ||
            !(__atomic_load_n(&c->reg_state, __ATOMIC_ACQUIRE) & FG_BUFFER_REGISTERED)) {
            if (sched && (fg_ctrl()->fg_paused != 0u || fg_ctrl()->fg_mode != 0u))
                last_rf = rf;
            if (fg_ctrl()->fg_paused != 0u) {
                idle_spins = 10u;
                do_usleep(5000u);
            } else if (++idle_spins >= 10u) {
                do_usleep(FG_IDLE_BACKOFF_US);
            } else {
                do_usleep(200u);
            }
            continue;
        }
        idle_spins = 0u;
        last_rf = rf;

        /* Real frame N JUST landed on HDMI! All 4 GPU buffers (curr, prev, T# vel,
         * T# depth) are now 100% finished and quiescent — dispatch fg_blend.s now
         * so it never races with the graphics pipe clearing/writing velocity tiles. */
        uint64_t base_real_ts = __atomic_load_n(&sched->last_real_us, __ATOMIC_ACQUIRE);
        int64_t flip_arg = __atomic_load_n(&sched->last_flip_arg, __ATOMIC_RELAXED);
        uint32_t curr_idx = __atomic_load_n(&c->last_real_buf, __ATOMIC_ACQUIRE) & 1u;
        uint32_t seq = dispatch_fg_compute(s, c, sched, curr_idx, 0u);
        if (seq == 0u)
            continue;

        int32_t flip_rate = __atomic_load_n(&c->game_flip_rate, __ATOMIC_RELAXED);
        uint32_t base_frame_us = target_frame_us(s, c);
        /* 30->60 uses hardware 60 Hz pacing on BOTH 60 Hz TVs (rate 1) and 120 Hz TVs
         * (rate 3 -> hold2 SetFlipRate(1) = exact 2 VBlanks = 16.67 ms per flip, zero 3s drift). */
        int is_60hz = ((flip_rate == 1 || flip_rate == 3) && base_frame_us > 28000u);
        uint32_t avg_us = __atomic_load_n(&c->avg_dt_us, __ATOMIC_RELAXED);
        uint32_t paced_us = __atomic_load_n(&sched->paced_frame_us, __ATOMIC_RELAXED);
        uint32_t frame_us = fg_sched_select_frame_us(base_frame_us, paced_us, avg_us, is_60hz);

        uint32_t half_dt = frame_us >> 1; /* 16683 us for 30->60, 12500+ us for 40->80/VRR */
        /* 1200 us lead places buf[2] cleanly at the 50/50 midpoint on 120 Hz VRR
         * for both 40->80 (~12.5/12.5 ms) and 30->60 (~16.7/16.7 ms). */
        uint32_t margin_us = 1200u;
        uint32_t lead_dt = is_60hz ? 0u : ((half_dt > margin_us) ? (half_dt - margin_us) : half_dt);

        uint64_t target_us = base_real_ts + (uint64_t)lead_dt;
        uint64_t deadline_us = is_60hz
            ? (base_real_ts + 14500ull)
            : (base_real_ts + (uint64_t)frame_us - 1500ull);

        uint64_t last_fst_poll_us = 0ull;
        uint32_t cur_pending = 1u;

        for (;;) {
            uint64_t now = get_time();
            uint32_t fv = *fence;
            __atomic_store_n(&c->gpu_done_seq, fv, __ATOMIC_RELAXED);

            /* Strict monotonic abort if next real frame N+1 already hit HDMI */
            if (__atomic_load_n(&sched->real_flips, __ATOMIC_ACQUIRE) != rf)
                break;

            if (is_60hz && (!last_fst_poll_us || now >= last_fst_poll_us + 100ull ||
                            (fv >= seq && now >= target_us))) {
                uint64_t st0[16];
                last_fst_poll_us = now;
                if (poll_fst(get_fst, vo_h, st0) == 0)
                    cur_pending = (uint32_t)(st0[6] >> 32);
            }

            if (now >= deadline_us)
                break;
            if (fv >= seq && now >= target_us && (!is_60hz || cur_pending == 0u))
                break;

            if (target_us > now + 500ull)
                do_usleep(400u);
            else if (fv < seq || (is_60hz && cur_pending != 0u))
                do_usleep(100u);
            else
                __asm__ volatile("pause" ::: "memory");
        }

        if (*fence >= seq && vo_h > 0 &&
            __atomic_load_n(&sched->real_flips, __ATOMIC_ACQUIRE) == rf) {
            uint64_t now_flip = get_time();
            uint64_t min_gap = (uint64_t)(frame_us / 2u);
            if (last_fg_flip_us && now_flip > last_fg_flip_us &&
                (now_flip - last_fg_flip_us) < min_gap) {
                __atomic_fetch_add(&sched->skip_gap, 1u, __ATOMIC_RELAXED);
                __atomic_fetch_add(&c->fg_skip_cnt, 1u, __ATOMIC_RELAXED);
                continue;
            }
            uint64_t st[16];
            if (poll_fst(get_fst, vo_h, st) == 0) {
                int cb = (int)(st[7] & 0xffffffffu);
                uint32_t pending = (uint32_t)(st[6] >> 32);
                int late = ((cb == 0 || cb == 1) && base_real_ts && st[1] > base_real_ts);
                uint32_t max_pending = is_60hz ? 0u : 1u;
                if (!late && pending <= max_pending &&
                    (__atomic_load_n(&c->reg_state, __ATOMIC_ACQUIRE) & FG_BUFFER_REGISTERED) &&
                    vo_h == __atomic_load_n(&c->vo_handle, __ATOMIC_RELAXED)) {
                    int32_t rc = sub_flip(vo_h, 2, 1, flip_arg);
                    __atomic_store_n(&c->test_flip_rc, rc, __ATOMIC_RELAXED);
                    if (rc == 0) {
                        __atomic_fetch_add(&c->fg_flip_cnt, 1u, __ATOMIC_RELAXED);
                        last_fg_flip_us = now_flip;
                    } else {
                        __atomic_fetch_add(&sched->skip_rc, 1u, __ATOMIC_RELAXED);
                        __atomic_fetch_add(&c->fg_skip_cnt, 1u, __ATOMIC_RELAXED);
                    }
                } else {
                    if (late)
                        __atomic_fetch_add(&sched->skip_late, 1u, __ATOMIC_RELAXED);
                    else if (pending > max_pending)
                        __atomic_fetch_add(&sched->skip_pend, 1u, __ATOMIC_RELAXED);
                    __atomic_fetch_add(&c->fg_skip_cnt, 1u, __ATOMIC_RELAXED);
                }
            }
        } else {
            __atomic_fetch_add(&sched->skip_fence, 1u, __ATOMIC_RELAXED);
            __atomic_fetch_add(&c->fg_skip_cnt, 1u, __ATOMIC_RELAXED);
        }
    }
    return 0;
}

static void start_fg_pace_thread(const struct fg_rt_syms *s, struct fg_rt_ctx *c) {
    if (__atomic_load_n(&c->pace_started, __ATOMIC_RELAXED) || c->exec_count < 35u ||
        !c->fg_buf_va || !s->fn_pth_create || !s->fn_usleep || !s->fn_proc_time_us ||
        !s->fn_get_flip_st || !s->fn_submit_flip)
        return;
    void *thr = 0;
    volatile uint32_t *fence = (volatile uint32_t *)(uintptr_t)(c->fg_buf_va + FG_SCRATCH_OFF + FG_FENCE_OFF);
    *fence = 0u;
    fence[1] = 0u; /* last_skips for 60 Hz phase-nudge */
    volatile uint8_t *sh_dst = (volatile uint8_t *)(uintptr_t)(c->fg_buf_va + FG_SCRATCH_OFF + FG_SHADER_OFF);
    uint32_t j;
    for (j = 0u; j < s->shader_size; j++)
        sh_dst[j] = s->shader_code[j];
    __asm__ volatile("sfence" ::: "memory");
    c->pace_thr_rc = ((fn_pth_create_t)(uintptr_t)s->fn_pth_create)(
        &thr, 0, fg_pace_thread, 0, s->thr_name);
    c->pace_thr_handle = (uint64_t)(uintptr_t)thr;
    /* 1 = running, 2 = failed (distinct from running, prevents retry storm). */
    __atomic_store_n(&c->pace_started, (c->pace_thr_rc == 0) ? 1u : 2u, __ATOMIC_RELEASE);
    if (c->pace_thr_rc == 0 && c->vo_handle > 0 && s->fn_set_flip_rate) {
        int32_t hold_rate = (target_frame_us(s, c) > 28000u &&
                             __atomic_load_n(&c->game_flip_rate, __ATOMIC_RELAXED) == 3) ? 1 : 0;
        ((fn_set_flip_rate_t)(uintptr_t)s->fn_set_flip_rate)(c->vo_handle, hold_rate);
    }
}

static uint32_t dispatch_fg_compute(const struct fg_rt_syms *s, struct fg_rt_ctx *c,
                                    struct fg_pace_ctl *sched, uint32_t curr_idx,
                                    uint32_t bidi_mode) {
    uint64_t scratch_va;
    uint32_t seq;
    uint64_t cb_va;
    volatile uint32_t *cb;
    volatile uint32_t *fence;
    uint64_t src, dst;
    uint32_t n;
    struct agc_submit_info info;
    fn_agc_compute_t submit_compute;

    if (!c->fg_buf_va || !s->fn_agc_compute)
        return 0u;

    src = c->swap_bufs[curr_idx & 1u];
    if (!src)
        return 0u;

    scratch_va = c->fg_buf_va + FG_SCRATCH_OFF;
    fence = (volatile uint32_t *)(uintptr_t)(scratch_va + FG_FENCE_OFF);
    seq = __atomic_load_n(&c->pending_seq, __ATOMIC_RELAXED) + 1u;

    /* 2-slot ring buffer guard: ensure previous use of slot (seq - 2) finished on GPU */
    if (seq > 2u && *fence < seq - 2u) {
        uint32_t spins = 0u;
        while (*fence < seq - 2u && spins++ < 40u)
            ((fn_usleep_t)(uintptr_t)s->fn_usleep)(250u);
        if (*fence < seq - 2u) {
            __atomic_fetch_add(&c->fg_skip_cnt, 1u, __ATOMIC_RELAXED);
            return 0u;
        }
    }

    /* 2-slot ring buffer at +0x1000 / +0x2000 (4 KB per slot) */
    cb_va = scratch_va + ((seq & 1u) ? FG_CB1_OFF : FG_CB0_OFF);
    cb = (volatile uint32_t *)(uintptr_t)cb_va;
    dst = c->fg_buf_va;
    n = 0u;

    if ((s->flags & 8u) && s->shader_size > 0u && c->swap_bufs[0] && c->swap_bufs[1]) {
        uint64_t sh_va = scratch_va + FG_SHADER_OFF; /* 256-byte aligned gfx1013 ISA */
        uint64_t desc_va = scratch_va + ((seq & 1u) ? FG_DESC1_OFF : FG_DESC0_OFF);
        volatile uint32_t *dt = (volatile uint32_t *)(uintptr_t)desc_va;
        const volatile uint32_t *vel_td = (const volatile uint32_t *)(uintptr_t)(scratch_va + FG_VEL_TD_OFF);
        uint32_t sw = __atomic_load_n(&c->swap_w, __ATOMIC_ACQUIRE);
        uint32_t sh = __atomic_load_n(&c->swap_h, __ATOMIC_ACQUIRE);
        uint32_t out_w = sw ? sw : 3840u;
        uint32_t out_h = sh ? sh : 2160u;
        uint32_t inv_w = 0x39888889u, inv_h = 0x39f2b9d6u;
        uint32_t half_w = 0x44f00000u, half_h = 0x44870000u;
        uint32_t vel_w = 2112u, vel_h = 1188u, vel_ok = 0u;

        if (out_w == 2560u) {
            inv_w = 0x39cccccdu; inv_h = 0x3a360b61u;
            half_w = 0x44a00000u; half_h = 0x44340000u;
        } else if (out_w == 1920u) {
            inv_w = 0x3a088889u; inv_h = 0x3a72b9d6u;
            half_w = 0x44700000u; half_h = 0x44070000u;
        } else {
            out_w = 3840u; out_h = 2160u;
        }

        /* Auto-detect 8-bit SDR vs 10-bit HDR from live swap[0] pixel:
         * 10-bit HDR (R10G10B10A2) always has top 2 alpha bits = 11 (0xc0000000);
         * 8-bit SDR has varying alpha (e.g. 0x00, 0x55) — latch SDR on first non-HDR pixel. */
        uint32_t rs = __atomic_load_n(&c->reg_state, __ATOMIC_ACQUIRE);
        if (!(rs & FG_BUFFER_SDR)) {
            uint32_t v = *(const volatile uint32_t *)(uintptr_t)(c->swap_bufs[0] + 0x00200000ull);
            if (v && (v & 0xc0000000u) != 0xc0000000u)
                rs = __atomic_fetch_or(&c->reg_state, FG_BUFFER_SDR, __ATOMIC_RELEASE) | FG_BUFFER_SDR;
        }
        uint32_t img_fmt = (rs & FG_BUFFER_SDR)
                           ? 0x03800000u : 0x03200000u; /* GFX10 8_8_8_8_UNORM (56) vs 2_10_10_10_UNORM (50) */
        uint64_t bva[3] = { c->swap_bufs[curr_idx], c->swap_bufs[curr_idx ^ 1u], dst };
        int bi;
        for (bi = 0; bi < 3; bi++)
            fill_swap_tsharp(dt + bi * 8, bva[bi], out_w, out_h, img_fmt);
        copy8(dt + 24, vel_td);
        if (vel_td[0] != 0u) {
            uint32_t w = (((vel_td[2] & 0xfffu) << 2) | ((vel_td[1] >> 30) & 3u)) + 1u;
            uint32_t h = ((vel_td[2] >> 14) & 0x3fffu) + 1u;
            if (w >= 640u && w <= 3840u && h >= 360u && h <= 2160u) {
                vel_w = w;
                vel_h = h;
                vel_ok = 1u;
            }
        }
        /* +0x80: vel_w, vel_h, vel_ok, max_x */
        dt[32] = vel_w;
        dt[33] = vel_h;
        dt[34] = vel_ok;
        dt[35] = out_w - 1u;
        /* +0x90: max_y, hud_top_y, hud_mm_x, hud_mm_y (scaled proportionally from 4K)
         * Mask the full bottom-left minimap + health/armor bars (~700x540 at 4K);
         * subtitles, phone notifications, and street names are protected pixel-accurately
         * by diff_p/diff_q < 0.025 (v1.32 proven threshold) without frozen corner squares. */
        dt[36] = out_h - 1u;
        dt[37] = 0u;
        dt[38] = (out_w * 700u) / 3840u;
        dt[39] = (out_h * 1620u) / 2160u;
        /* +0xa0: IEEE-754 bits of 1/out_w, 1/out_h, 0.5*out_w, 0.5*out_h */
        dt[40] = inv_w;
        dt[41] = inv_h;
        dt[42] = half_w;
        dt[43] = half_h;
        /* +0xb0: hud_br_x, hud_br_y (disabled — covered by diff_p/diff_q), ret_x0, ret_y0 */
        dt[44] = out_w;
        dt[45] = out_h;
        dt[46] = (out_w >> 1) - 24u;
        dt[47] = (out_h >> 1) - 24u;
        /* +0xc0: atw_dx, +0xc4: depth_ok, +0xc8: atw_dy, +0xe0..+0xff: T# depth */
        {
            const volatile uint32_t *dep_td = (const volatile uint32_t *)(uintptr_t)(scratch_va + FG_DEP_TD_OFF);
            uint32_t dep_ok = 0u, atw_dx_bits = 0u, atw_dy_bits = 0u;
            if (!vel_ok)
                return 0u;
            copy8(dt + 56, dep_td);
            if (vel_ok && dep_td[0] != 0u) {
                uint32_t dw = (((dep_td[2] & 0xfffu) << 2) | ((dep_td[1] >> 30) & 3u)) + 1u;
                uint32_t dh = ((dep_td[2] >> 14) & 0x3fffu) + 1u;
                if (dw == vel_w && dh == vel_h)
                    dep_ok = 1u;
            }
            if (sched && dep_ok && __atomic_load_n(&sched->pad_calls, __ATOMIC_RELAXED) > 0u) {
                /* Auto-calibrate from previous slot's raw_mv at (1600, 1000) vs previous stick */
                const volatile uint32_t *prev_dt = (const volatile uint32_t *)(uintptr_t)(
                    scratch_va + ((seq & 1u) ? FG_DESC0_OFF : FG_DESC1_OFF));
                int32_t raw_x_q8 = fg_f32_bits_to_q8(prev_dt[52]);
                int32_t raw_y_q8 = fg_f32_bits_to_q8(prev_dt[53]);
                int32_t mv_dx_q8 = (int32_t)(((int64_t)raw_x_q8 * (int64_t)(out_w >> 1)) / (int64_t)vel_w);
                int32_t mv_dy_q8 = (int32_t)(((int64_t)raw_y_q8 * (int64_t)(out_h >> 1)) / (int64_t)vel_h);
                fg_atw_update_calib(sched, sched->game_rx, sched->game_ry, mv_dx_q8, mv_dy_q8);
                /* Read latest right-stick state pushed by libScePad hook (safe for both
                 * scePadReadState and scePadRead without an extra syscall). */
                int32_t live_rx = __atomic_load_n(&sched->pad_rx, __ATOMIC_RELAXED);
                int32_t live_ry = __atomic_load_n(&sched->pad_ry, __ATOMIC_RELAXED);
                if (fg_ctrl()->atw_disabled == 0u)
                    fg_atw_compute_nudge_bits(sched, live_rx, live_ry, &atw_dx_bits, &atw_dy_bits);
                sched->game_rx = live_rx;
                sched->game_ry = live_ry;
            }
            dt[48] = bidi_mode ? 0u : atw_dx_bits;
            dt[49] = dep_ok;
            dt[50] = bidi_mode ? 0u : atw_dy_bits;
            {
                uint32_t pp = __atomic_load_n(&fg_ctrl()->pp_flags, __ATOMIC_RELAXED);
                /* +0xcc: bits[1:0]=bidi_mode (0=LowLat, 1=Smooth2x, 2=Smooth3x t=1/3, 3=Smooth3x t=2/3),
                 *        [15:8]=rcas_sharp (0..100), [17:16]=depth_fx, [31:24]=dof_focus */
                dt[51] = (bidi_mode & 3u)
                       | ((pp & 0xffu) << 8)
                       | (((pp >> 8) & 0x3u) << 16)
                       | (((pp >> 16) & 0xffu) << 24);
            }
        }

        /* COMPUTE_PGM_LO / HI (sh_off 0x20c) */
        cb[n++] = 0xc0027602u; cb[n++] = 0x0000020cu;
        cb[n++] = (uint32_t)(sh_va >> 8);
        cb[n++] = (uint32_t)(sh_va >> 40);
        /* COMPUTE_PGM_RSRC1 / RSRC2 (sh_off 0x212) */
        cb[n++] = 0xc0027602u; cb[n++] = 0x00000212u;
        cb[n++] = 0xc02c01c7u;
        cb[n++] = 0x00000984u;
        /* COMPUTE_PGM_RSRC3 (sh_off 0x228) */
        cb[n++] = 0xc0017602u; cb[n++] = 0x00000228u;
        cb[n++] = 0x00000000u;
        /* COMPUTE_NUM_THREAD_X / Y / Z (sh_off 0x207): 8x8x1 = Wave64 */
        cb[n++] = 0xc0037602u; cb[n++] = 0x00000207u;
        cb[n++] = 8u; cb[n++] = 8u; cb[n++] = 1u;
        /* COMPUTE_RESOURCE_LIMITS + STATIC_THREAD_MGMT_SE0..1 (sh_off 0x215) */
        cb[n++] = 0xc0037602u; cb[n++] = 0x00000215u;
        cb[n++] = 0x00000000u; cb[n++] = 0xffffffffu; cb[n++] = 0xffffffffu;
        /* COMPUTE_STATIC_THREAD_MGMT_SE2..3 (sh_off 0x219) */
        cb[n++] = 0xc0027602u; cb[n++] = 0x00000219u;
        cb[n++] = 0xffffffffu; cb[n++] = 0xffffffffu;
        /* COMPUTE_USER_DATA_0..1 (sh_off 0x240): 64-bit ptr to descriptor table */
        cb[n++] = 0xc0027602u; cb[n++] = 0x00000240u;
        cb[n++] = (uint32_t)(desc_va & 0xffffffffu);
        cb[n++] = (uint32_t)(desc_va >> 32);
        /* PKT3_DISPATCH_DIRECT (opcode 0x15, count 3, shader_type=1) */
        cb[n++] = 0xc0031502u;
        cb[n++] = (out_w + 7u) >> 3;
        cb[n++] = (out_h + 7u) >> 3;
        cb[n++] = 1u;
        cb[n++] = 0x00000005u; /* COMPUTE_SHADER_EN | FORCE_START_AT_000 (Wave64) */
    } else {
        return 0u;
    }
    emit_release_mem(cb + n, scratch_va + 0x100u, seq);
    n += 8u;
    __asm__ volatile("sfence" ::: "memory");

    info.cmd_va = cb_va;
    info.num_dwords = n;
    info.flags = 0u;
    info.pad[0] = 0u; info.pad[1] = 0u; info.pad[2] = 0u;
    submit_compute = (fn_agc_compute_t)(uintptr_t)s->fn_agc_compute;
    c->gpu_rc1 = submit_compute(0x48u, &info);
    if (c->gpu_rc1 == 0) {
        __atomic_store_n(&c->pending_seq, seq, __ATOMIC_RELEASE);
        return seq;
    }
    return 0u;
}

static __attribute__((noinline)) const uint32_t *get_param_td(const void *params, int k) {
    uint64_t pk = ((const uint64_t *)params)[k];
    if ((pk - 0x100000000ull) >= 0x3f00000000ull || (pk & 7ull)) return 0;
    uint64_t sub = *(const uint64_t *)(uintptr_t)(pk + 8u);
    if ((sub - 0x100000000ull) >= 0x3f00000000ull || (sub & 7ull)) return 0;
    uint64_t tptr = *(const uint64_t *)(uintptr_t)(sub + 0x78u);
    if ((tptr - 0x100000000ull) >= 0x3f00000000ull || (tptr & 3ull)) return 0;
    return (const uint32_t *)(uintptr_t)tptr;
}

static __attribute__((noinline)) void *run_upscaler_frame(uint32_t mode, void *out, void *ctx, void *params) {
    const struct fg_rt_syms *s = fg_syms();
    struct fg_rt_ctx *c = fg_ctx();
    uint64_t now = 0;
    fn_proc_time_us_t get_time = (fn_proc_time_us_t)(uintptr_t)s->fn_proc_time_us;
    fn_upscaler_exec_t orig = (fn_upscaler_exec_t)(uintptr_t)(mode == 6u ? s->fn_taa2u_exec : s->fn_pssr_exec);
    void *ret;

    c->exec_count++;
    c->exec_mode = mode;

    if (c->fg_buf_va && params) {
        const uint32_t *td = get_param_td(params, 5);
        uint32_t vw = 0u, vh = 0u, v_base = 0u;
        if (td) {
            volatile uint32_t *vd = (volatile uint32_t *)(uintptr_t)(c->fg_buf_va + FG_SCRATCH_OFF + FG_VEL_TD_OFF);
            copy8(vd, td);
            v_base = td[0];
            vw = (((td[2] & 0xfffu) << 2) | ((td[1] >> 30) & 3u)) + 1u;
            vh = ((td[2] >> 14) & 0x3fffu) + 1u;
        }
        /* Auto-discover matching-dimension R32_FLOAT/D32_FLOAT Depth T# in params[0..7] */
        if (vw >= 640u && vh >= 360u) {
            int k;
            for (k = 0; k < 8; k++) {
                if (k == 5) continue;
                td = get_param_td(params, k);
                if (!td) continue;
                uint32_t dw = (((td[2] & 0xfffu) << 2) | ((td[1] >> 30) & 3u)) + 1u;
                uint32_t dh = ((td[2] >> 14) & 0x3fffu) + 1u;
                uint32_t fmt = (td[1] >> 20) & 0x1ffu;
                /* GFX10 IMG_FORMAT_32_FLOAT == 0x16 (22) */
                if (dw == vw && dh == vh && td[0] != v_base && fmt == 0x16u) {
                    volatile uint32_t *dd = (volatile uint32_t *)(uintptr_t)(c->fg_buf_va + FG_SCRATCH_OFF + FG_DEP_TD_OFF);
                    copy8(dd, td);
                    break;
                }
            }
        }
    }
    if ((s->flags & 4u) &&
        (__atomic_load_n(&c->reg_state, __ATOMIC_ACQUIRE) & FG_BUFFER_REGISTERED)) {
        start_fg_pace_thread(s, c);
    }

    if (get_time) {
        now = get_time();
        pace_game_frame(s, c, &now);
        if (c->last_exec_us && now > c->last_exec_us) {
            uint32_t dt = (uint32_t)(now - c->last_exec_us);
            uint32_t prev_avg = __atomic_load_n(&c->avg_dt_us, __ATOMIC_RELAXED);
            uint32_t new_avg = prev_avg ? ((prev_avg * 7u + dt) >> 3) : dt;
            c->last_dt_us = dt;
            __atomic_store_n(&c->avg_dt_us, new_avg, __ATOMIC_RELAXED);
        }
        c->last_exec_us = now;
    }

    ret = orig(out, ctx, params);
    return ret;
}

__attribute__((used, visibility("hidden")))
int32_t fg_hook_reg_bufs2(int32_t handle, int32_t set_idx, int32_t start_idx,
                          const void *bufs, int32_t num, const void *attr,
                          int32_t category, void *option) {
    const struct fg_rt_syms *s = fg_syms();
    struct fg_rt_ctx *c = fg_ctx();
    fn_reg_bufs2_t orig = (fn_reg_bufs2_t)(uintptr_t)s->fn_reg_bufs2;
    __atomic_fetch_or(&c->reg_state, 0x10u, __ATOMIC_RELAXED);

    /* Fallback 120 Hz negotiation (#82): if sceVideoOutOpen missed the hook on slow/12.70
     * boots, negotiate 120 Hz right before RegisterBuffers2 creates the swapchain. */
    {
        volatile uint32_t *f120_st = (volatile uint32_t *)(uintptr_t)(s->base + FORCE120_STATUS_RVA);
        if (handle >= 0 && *f120_st == 0u) {
            const uint64_t *f120_sym = (const uint64_t *)(uintptr_t)(s->base + FORCE120_SYM_RVA);
            if (f120_sym[1] && f120_sym[2]) {
                typedef int32_t (*fn_vo_cfg_t)(int32_t, int32_t, int32_t, int32_t, int32_t);
                int32_t ok = (((fn_vo_cfg_t)(uintptr_t)f120_sym[1])(handle, 15, 0, 0, 0) > 0 &&
                              ((fn_vo_cfg_t)(uintptr_t)f120_sym[2])(handle, 15, 0, 0, 0) >= 0);
                *f120_st = ok ? 1u : 2u;
            }
        }
    }

    if (set_idx == 0 && start_idx == 0 && num == 2 && bufs) {
        const uint64_t *b = (const uint64_t *)bufs;
        uint32_t registration = FG_BUFFER_REGISTERED;
        __atomic_fetch_and(&c->reg_state, ~(FG_BUFFER_REGISTERED | FG_BUFFER_SDR), __ATOMIC_ACQ_REL);
        __atomic_store_n(&c->vo_handle, handle, __ATOMIC_RELAXED);
        __atomic_store_n(&c->swap_bufs[0], b[0], __ATOMIC_RELEASE);
        __atomic_store_n(&c->swap_bufs[1], b[4], __ATOMIC_RELEASE); /* sizeof(SceVideoOutBuffers) == 32 bytes */
        /* Infer actual swapchain resolution from swap[0]/swap[1] stride (no attr deref):
         * 4K = ~31.9 MB (0x01fe0000), 1440p = ~14.2 MB, 1080p = ~8.0 MB */
        uint16_t inf_w = 3840u, inf_h = 2160u;
        if (b[0] && b[4]) {
            uint64_t mb = ((b[4] > b[0]) ? (b[4] - b[0]) : (b[0] - b[4])) >> 20;
            if (mb >= 4u && mb < 12u) {
                inf_w = 1920u;
                inf_h = 1080u;
            } else if (mb >= 12u && mb < 24u) {
                inf_w = 2560u;
                inf_h = 1440u;
            }
        }
        __atomic_store_n(&c->swap_w, inf_w, __ATOMIC_RELEASE);
        __atomic_store_n(&c->swap_h, inf_h, __ATOMIC_RELEASE);
        __atomic_fetch_or(&c->reg_state, 1u, __ATOMIC_RELAXED);

        if (c->fg_buf_va) {
            volatile uint32_t *vel_td = (volatile uint32_t *)(uintptr_t)(c->fg_buf_va + FG_SCRATCH_OFF + FG_VEL_TD_OFF);
            volatile uint32_t *dep_td = (volatile uint32_t *)(uintptr_t)(c->fg_buf_va + FG_SCRATCH_OFF + FG_DEP_TD_OFF);
            vel_td[0] = 0u;
            dep_td[0] = 0u;
            registration |= FG_BUFFER_REREGISTERED;
        } else if ((s->flags & 1u) && s->fn_alloc_dmem && s->fn_map_dmem && s->fn_dmem_size) {
            int64_t phys = 0;
            void *va = 0;
            uint64_t dmem_sz = ((fn_dmem_size_t)(uintptr_t)s->fn_dmem_size)();
            uint64_t buf_sz = 0x02000000ull; /* 32 MB (>= 0x01fe0000 4K stride) */
            fn_alloc_dmem_t alloc_dmem = (fn_alloc_dmem_t)(uintptr_t)s->fn_alloc_dmem;
            fn_map_dmem_t map_dmem = (fn_map_dmem_t)(uintptr_t)s->fn_map_dmem;

            c->fg_alloc_rc = alloc_dmem(0, (int64_t)dmem_sz, buf_sz, 0x200000ull, 3, &phys);
            if (c->fg_alloc_rc == 0) {
                __atomic_fetch_or(&c->reg_state, 2u, __ATOMIC_RELAXED);
                /* prot 0x33 = CPU_RW | GPU_RW */
                c->fg_map_rc = map_dmem(&va, buf_sz, 0x33, 0, phys, 0x200000ull);
                if (c->fg_map_rc == 0 && va) {
                    __atomic_fetch_or(&c->reg_state, 4u, __ATOMIC_RELAXED);
                    c->fg_buf_phys = (uint64_t)phys;
                    fg_sched_reset((struct fg_pace_ctl *)(uintptr_t)((uint64_t)(uintptr_t)va + FG_SCRATCH_OFF + FG_SCHED_OFF));
                    __atomic_store_n(&c->fg_buf_va, (uint64_t)(uintptr_t)va, __ATOMIC_RELEASE);
                }
            }
        }

        /* A later game registration replaces the display buffer list. Keep
         * buffer 2 in that list, reusing its existing allocation. */
        if (c->fg_buf_va) {
            uint64_t bufs3[12];
            int32_t rc;
            int i;
            for (i = 0; i < 12; i++)
                bufs3[i] = (i < 8) ? b[i] : 0ull;
            bufs3[8] = c->fg_buf_va;
            rc = orig(handle, set_idx, start_idx, bufs3, 3, attr, category, option);
            c->fg_buf_rc = rc;
            if (rc >= 0) {
                __atomic_fetch_or(&c->reg_state, registration, __ATOMIC_RELEASE);
                return rc;
            }
        }
    }

    return orig(handle, set_idx, start_idx, bufs, num, attr, category, option);
}

__attribute__((used, visibility("hidden")))
int32_t fg_hook_submit_flip(int32_t handle, int32_t buf_idx, int32_t flip_mode, int64_t flip_arg) {
    const struct fg_rt_syms *s = fg_syms();
    fg_ctx()->flip_count++;
    return ((fn_submit_flip_t)(uintptr_t)s->fn_submit_flip)(handle, buf_idx, flip_mode, flip_arg);
}

__attribute__((used, visibility("hidden")))
int32_t fg_hook_set_flip_rate(int32_t handle, int32_t rate) {
    const struct fg_rt_syms *s = fg_syms();
    struct fg_rt_ctx *c = fg_ctx();
    __atomic_store_n(&c->game_flip_rate, rate, __ATOMIC_RELAXED);
    if ((s->flags & 4u) &&
        (__atomic_load_n(&c->reg_state, __ATOMIC_ACQUIRE) & FG_BUFFER_REGISTERED) &&
        __atomic_load_n(&c->pace_started, __ATOMIC_ACQUIRE) == 1u &&
        c->pace_thr_rc == 0 && rate > 0) {
        /* 30->60 on 120 Hz (rate==3): hold2 (SetFlipRate(1) = hardware 60.00 Hz);
         * 40->80 / 30->60 on 60 Hz: SetFlipRate(0) (120 Hz VRR / 60 Hz). */
        rate = (rate == 3 && target_frame_us(s, c) > 28000u) ? 1 : 0;
    } else if (rate > 2) {
        rate = 1; /* avoid SetFlipRate(3) boot crash on some 120 Hz displays; pace_game_frame holds 30 FPS */
    }
    return ((fn_set_flip_rate_t)(uintptr_t)s->fn_set_flip_rate)(handle, rate);
}

__attribute__((used, visibility("hidden")))
int32_t fg_hook_get_flip_status(int32_t handle, void *status_ptr) {
    const struct fg_rt_syms *s = fg_syms();
    struct fg_rt_ctx *c = fg_ctx();
    int32_t rc = ((fn_get_flip_st_t)(uintptr_t)s->fn_get_flip_st)(handle, status_ptr);

    if (rc == 0 && status_ptr) {
        struct fg_pace_ctl *sched = fg_sched(c);
        if (sched && !__atomic_exchange_n(&sched->busy, 1u, __ATOMIC_ACQUIRE)) {
            const uint64_t *st = (const uint64_t *)status_ptr;
            uint64_t count = st[0];
            if (count != sched->last_flip_count) {
                int cb = (int)(st[7] & 0xffffffffu);
                int i;
                sched->last_flip_count = count;
                for (i = 0; i < 8; i++)
                    c->flip_st_raw[i] = st[i];
                if (cb == 2) {
                    c->saw_buf2++;
                } else if (cb == 0 || cb == 1) {
                    uint32_t wait_us = fg_sched_wait_us(st[2], st[4], s->tsc_khz);
                    __atomic_store_n(&sched->last_flip_arg, (int64_t)st[3], __ATOMIC_RELAXED);
                    __atomic_store_n(&c->last_real_buf, (uint32_t)cb, __ATOMIC_RELEASE);
                    fg_sched_on_real_flip(sched, st[1], wait_us);
                }
            }
            __atomic_store_n(&sched->busy, 0u, __ATOMIC_RELEASE);
        }
    }
    return rc;
}

static inline void record_pad_stick(int32_t handle, const void *data) {
    struct fg_pace_ctl *sched = fg_sched(fg_ctx());
    if (data) {
        const uint8_t *b = (const uint8_t *)data;
        uint32_t btns = *(const uint32_t *)data;
        __atomic_store_n((uint32_t *)(fg_base() + (uint64_t)VT_PAD_BTN_RVA), btns, __ATOMIC_RELAXED);
        if (sched) {
            __atomic_store_n(&sched->pad_handle, handle, __ATOMIC_RELAXED);
            __atomic_store_n(&sched->pad_rx, (int32_t)b[6] - 128, __ATOMIC_RELAXED);
            __atomic_store_n(&sched->pad_ry, (int32_t)b[7] - 128, __ATOMIC_RELAXED);
            __atomic_fetch_add(&sched->pad_calls, 1u, __ATOMIC_RELAXED);
        }
    }
}

__attribute__((used, visibility("hidden")))
int32_t fg_hook_pad_read_state(int32_t handle, void *data) {
    const struct fg_rt_syms *s = fg_syms();
    int32_t rc = ((fn_pad_read_state_t)(uintptr_t)s->fn_pad_read_state)(handle, data);
    if (rc == 0)
        record_pad_stick(handle, data);
    return rc;
}

__attribute__((used, visibility("hidden")))
int32_t fg_hook_pad_read(int32_t handle, void *data, int32_t count) {
    const struct fg_rt_syms *s = fg_syms();
    int32_t rc = ((fn_pad_read_t)(uintptr_t)s->fn_pad_read_state)(handle, data, count);
    if (rc > 0)
        record_pad_stick(handle, data);
    return rc;
}

__attribute__((used, visibility("hidden")))
void *fg_hook_taa2u_exec(void *out, void *ctx, void *params) {
    return run_upscaler_frame(6u, out, ctx, params);
}

__attribute__((used, visibility("hidden")))
void *fg_hook_pssr_exec(void *out, void *ctx, void *params) {
    return run_upscaler_frame(5u, out, ctx, params);
}

typedef int64_t (*fn_submit_dcb_t)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);

__attribute__((used, visibility("hidden")))
int64_t fg_hook_submit_dcb(uint64_t a0, uint64_t a1, uint64_t a2,
                           uint64_t a3, uint64_t a4, uint64_t a5) {
    const struct fg_rt_syms *s = fg_syms();
    struct fg_rt_ctx *c = fg_ctx();
    struct fg_pace_ctl *sched = fg_sched(c);
    if (sched)
        __atomic_fetch_add(&sched->dcb_calls, 1u, __ATOMIC_RELAXED);
    /* Mode 2 (Smooth): populate EOP fence (eop_va/eop_val) for the latest queued
     * ring slot (tail - 1) and mark it ready after submitting the DCB to GPU. */
    uint32_t q_head = sched ? __atomic_load_n(&sched->held_head, __ATOMIC_ACQUIRE) : 0u;
    uint32_t q_tail = sched ? __atomic_load_n(&sched->held_tail, __ATOMIC_ACQUIRE) : 0u;
    volatile struct fg_held_slot *slot = (sched && q_head != q_tail)
        ? &sched->held_q[(q_tail - 1u) & 3u] : (volatile struct fg_held_slot *)0;
    uint32_t reflex_on = (sched && (__atomic_load_n(&fg_ctrl()->pp_flags, __ATOMIC_RELAXED) & (1u << 24))) ? 1u : 0u;
    int need_eop = (slot && __atomic_load_n(&slot->eop_val, __ATOMIC_RELAXED) == 0u) || reflex_on;
    int got_new_eop = 0;
    if (need_eop && valid_va(a0)) {
        const volatile uint64_t *qw = (const volatile uint64_t *)(uintptr_t)a0;
        uint64_t cur_va = qw[0];
        uint32_t cur_dw = (uint32_t)(qw[1] & 0xffffffffull);
        if (valid_va(cur_va) && cur_dw >= 4u && cur_dw <= 0x100000u) {
            uint32_t hop;
            for (hop = 0u; hop < 2u && cur_dw >= 4u; hop++) {
                const volatile uint32_t *t4 =
                    (const volatile uint32_t *)(uintptr_t)(cur_va + (uint64_t)(cur_dw - 4u) * 4ull);
                if (t4[0] != 0xc0023f00u)
                    break;
                uint64_t ib_va = (uint64_t)t4[1] | ((uint64_t)t4[2] << 32);
                uint32_t ib_dw = t4[3] & 0xfffffu;
                if (!valid_va(ib_va) || ib_dw < 6u || ib_dw > 0x100000u)
                    break;
                cur_va = ib_va;
                cur_dw = ib_dw;
            }
            const volatile uint32_t *dw = (const volatile uint32_t *)(uintptr_t)cur_va;
            if (cur_dw >= 6u && dw[0] == 0xc0064900u) {
                uint64_t eva = (uint64_t)dw[3] | ((uint64_t)dw[4] << 32);
                uint32_t eval = dw[5];
                if (slot && __atomic_load_n(&slot->eop_val, __ATOMIC_RELAXED) == 0u) {
                    slot->eop_va = eva;
                    __atomic_store_n(&slot->eop_val, eval, __ATOMIC_RELEASE);
                }
                if (reflex_on && valid_va(eva) && eval != 0u && eval != sched->reflex_eop_val) {
                    sched->reflex_prev_val = sched->reflex_eop_val;
                    sched->reflex_eop_va   = eva;
                    sched->reflex_eop_val  = eval;
                    got_new_eop = 1;
                }
            }
        }
    }
    int64_t rc = ((fn_submit_dcb_t)(uintptr_t)s->fn_submit_dcb)(a0, a1, a2, a3, a4, a5);
    if (slot)
        __atomic_store_n(&slot->ready, 1u, __ATOMIC_RELEASE);
    /* PS5 Reflex / Anti-Lag: Frame N is now running on GPU (zero GPU bubble).
     * Wait briefly (12 ms cap) for Frame N-1 EOP fence so CPU never queues >1 frame ahead. */
    if (reflex_on && got_new_eop && sched->reflex_prev_val != 0u && s->fn_usleep) {
        const volatile uint32_t *eop_p = (const volatile uint32_t *)(uintptr_t)sched->reflex_eop_va;
        uint32_t target = sched->reflex_prev_val;
        fn_usleep_t do_usleep = (fn_usleep_t)(uintptr_t)s->fn_usleep;
        uint32_t spins = 0u;
        while ((int32_t)(*eop_p - target) < 0 && spins++ < 120u)
            do_usleep(100u);
    }
    return rc;
}

typedef uint32_t *(*fn_dcb_set_flip_t)(void *, uint32_t, int32_t, uint32_t, int64_t);

/* Hook for libSceAgc sceAgcDcbSetFlip(dcb, vo_handle, buf_idx, flip_mode, flip_arg).
 * Mode 1 (Low-Latency, fg_mode==0): pass-through untouched (0 ms holdback).
 * Mode 2 (Smooth, fg_mode==1): pushes active 3D gameplay frames into a 4-slot
 * lock-free FIFO ring with 0 ms CPU stall, and instantly bypasses + drains on
 * Pause/Options/Map/2D frames (where TAA2U/PSSR exec_count stopped ticking). */
__attribute__((used, visibility("hidden")))
uint32_t *fg_hook_dcb_set_flip(void *dcb, uint32_t vo_handle, int32_t buf_idx,
                               uint32_t flip_mode, int64_t flip_arg) {
    const struct fg_rt_syms *s = fg_syms();
    struct fg_rt_ctx *c = fg_ctx();
    struct fg_pace_ctl *sched = fg_sched(c);
    uint64_t fn = s->fn_dcb_set_flip;
    if (!fn && sched)
        fn = sched->fn_dcb_set_flip;
    if (!fn)
        return (uint32_t *)0;

    if (sched) {
        __atomic_fetch_add(&sched->sf_calls, 1u, __ATOMIC_RELAXED);
        uint32_t exec_now = __atomic_load_n(&c->exec_count, __ATOMIC_RELAXED);
        int is_3d = (exec_now >= 350u && exec_now != sched->last_sf_exec);
        sched->last_sf_exec = exec_now;

        uint32_t q_head = __atomic_load_n(&sched->held_head, __ATOMIC_ACQUIRE);
        uint32_t q_tail = __atomic_load_n(&sched->held_tail, __ATOMIC_RELAXED);
        int want_smooth = (is_3d && fg_ctrl()->fg_mode != 0u && fg_ctrl()->fg_paused == 0u &&
                           __atomic_load_n(&c->pace_started, __ATOMIC_ACQUIRE) == 1u &&
                           (__atomic_load_n(&c->reg_state, __ATOMIC_ACQUIRE) & FG_BUFFER_REGISTERED));
        /* Once Smooth has taken over flipping via CPU sceVideoOutSubmitFlip, NEVER mix
         * back to GPU DCB orig_sceAgcDcbSetFlip on Options/Pause/FG-OFF (prevents the
         * PS5 AGC DCB flip deadlock / CE-108255-1!). Route non-3D/paused frames through
         * the ring with skip_fg (0x80000000) so they flip immediately with 0 ms holdback. */
        if ((want_smooth || sched->sf_taken_over != 0u) && (buf_idx == 0 || buf_idx == 1)) {
            sched->sf_taken_over = 1u;
            /* If ring is temporarily full (3 pending), wait briefly for consumer */
            if ((q_tail - q_head) >= 3u && s->fn_usleep) {
                fn_usleep_t do_usleep = (fn_usleep_t)(uintptr_t)s->fn_usleep;
                uint32_t w = 0u;
                while ((q_tail - __atomic_load_n(&sched->held_head, __ATOMIC_ACQUIRE)) >= 3u && w++ < 200u)
                    do_usleep(100u);
            }
            volatile struct fg_held_slot *slot = &sched->held_q[q_tail & 3u];
            slot->buf     = (uint32_t)buf_idx;
            slot->mode    = (flip_mode & 0x7fffffffu) | (want_smooth ? 0u : 0x80000000u);
            slot->arg     = (uint64_t)flip_arg;
            slot->eop_va  = 0ull;
            slot->eop_val = 0u;
            slot->ready   = 0u;
            sched->sf_pkt0 = 0x534d5448u; /* "SMTH" = Smooth CPU flip path active */
            __atomic_store_n(&sched->held_flush, want_smooth ? 0u : 1u, __ATOMIC_RELEASE);
            __atomic_store_n(&sched->held_tail, q_tail + 1u, __ATOMIC_RELEASE);
            if (valid_va((uint64_t)(uintptr_t)dcb))
                return *(uint32_t **)dcb;
            return (uint32_t *)0;
        }
    }
    uint32_t *pkt = ((fn_dcb_set_flip_t)(uintptr_t)fn)(
        dcb, vo_handle, buf_idx, flip_mode, flip_arg);
    if (sched && valid_va((uint64_t)(uintptr_t)pkt))
        sched->sf_pkt0 = pkt[0];
    return pkt;
}
