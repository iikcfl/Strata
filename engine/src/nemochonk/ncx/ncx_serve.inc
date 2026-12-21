// ncx_serve.inc - `ncx serve`: the Strata engine line protocol (stdin/stdout) on the ncx runtime, with conversation prefix reuse,
// --batch N concurrent decode slots (BGEN/BT/BDONE/BSTOP/BYIELD), batched INT8-ring DMTP-5 + lookup verify (--batch-mtp K),
// cross-slot GPU-to-GPU D2D prefix cloning, host-RAM conversation parking, and GPU candidate / sampled speculative decode.
// Included by ncx_main.cu after the Engine definition.
//
// Protocol (same lines as strata-nemochonk --serve):
//   out:  INFO ... [batch_slots=N]   once, then  READY <max_ctx> stop
//   in :  GEN <max_new> [temperature=F] [top_p=F] [min_p=F] [top_k=N] [seed=N] [prefill=1] <comma separated token ids>
//         BGEN <slot> <max_new> [keys...] <comma separated token ids>
//         STOP | BSTOP <slot> | BYIELD <slot> | QUIT
//   out:  RESUME <n>          prompt tokens served from the cache (only when n > 0)
//         PP <done> <total> <ms> <tok/s>
//         YIELDED <slot> <done>
//         T <id> | BT <slot> <id>
//         DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> <mtp_acc> <mtp_drafted> <reused> <expert_hits> <expert_lookups> [<pred_dr> <pred_acc>]
//         BADM <slot> <0|1>
//         BDONE <slot> <gen> <finish> <tg_ms> [drafts=<dr>:<acc>]

struct NcxImgSig {
    uint64_t hash = 0;
    uint64_t bytes = 0;
    int n_tokens = 0;
};

static bool ncx_hash_file(const std::string& path, uint64_t& hash_out, uint64_t& bytes_out) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    uint64_t h = 14695981039346656037ull;
    uint64_t tot = 0;
    uint8_t buf[65536];
    for (;;) {
        const size_t n = std::fread(buf, 1, sizeof(buf), fp);
        if (n == 0) break;
        tot += n;
        for (size_t i = 0; i < n; ++i) { h ^= buf[i]; h *= 1099511628211ull; }
    }
    const bool ok = !std::ferror(fp);
    std::fclose(fp);
    if (!ok) return false;
    hash_out = h;
    bytes_out = tot;
    return true;
}

static bool ncx_imgs_prefix_match(const std::vector<NcxImgSig>& c_imgs, const std::vector<uint64_t>& req_h, const std::vector<uint64_t>& req_b) {
    if (c_imgs.size() > req_h.size()) return false;
    for (size_t i = 0; i < c_imgs.size(); ++i) {
        if (c_imgs[i].hash != req_h[i] || c_imgs[i].bytes != req_b[i]) return false;
    }
    return true;
}

static bool ncx_imgs_match_live(const std::vector<NcxImgSig>& c_imgs, const std::vector<NcxImgSig>& live_imgs) {
    if (c_imgs.size() > live_imgs.size()) return false;
    for (size_t i = 0; i < c_imgs.size(); ++i) {
        if (c_imgs[i].hash != live_imgs[i].hash || c_imgs[i].bytes != live_imgs[i].bytes || c_imgs[i].n_tokens != live_imgs[i].n_tokens) return false;
    }
    return true;
}

struct NcxCkpt {
    std::vector<int> toks;      // tokens covered by the state (size == pos)
    std::vector<uint8_t> blob;  // per GDP layer: q_conv, k_conv, v_conv, ssm
    std::vector<NcxImgSig> imgs;  // complete images whose [IMG] placeholders lie inside toks
    uint64_t used = 0;
    // MTP drafter state (sp-draft): mtp_ok == the MTP cells cover up to toks.size()-1 when saved.
    bool mtp_ok = false;
    std::vector<uint16_t> hprev;
};

static size_t ncx_ckpt_layer_bytes() { return (size_t)(DQ + DK + DV) * 3 * 2 + (size_t)GDP_HEADS * GDP_V * GDP_QK * 4; }

static void ncx_ckpt_save(Engine& e, NcxCkpt& c) {
    c.blob.resize(ncx_ckpt_layer_bytes() * 32);
    size_t off = 0;
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        if (off + ncx_ckpt_layer_bytes() > c.blob.size()) c.blob.resize(off + ncx_ckpt_layer_bytes());
        uint8_t* b = c.blob.data() + off;
        CK(cudaMemcpyAsync(b, l.gdp.q_conv, (size_t)DQ * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)DQ * 6, l.gdp.k_conv, (size_t)DK * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK) * 6, l.gdp.v_conv, (size_t)DV * 6, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK + DV) * 6, l.gdp.ssm, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyDeviceToHost, e.st));
        off += ncx_ckpt_layer_bytes();
    }
    c.blob.resize(off);
    c.mtp_ok = (e.cur_slot == 0 || e.batch_mtp_k > 0) && e.mtp.loaded && e.mtp.mpos == e.pos - 1 && e.mtp.mpos >= 0;
    if (c.mtp_ok) {
        c.hprev.resize((size_t)H);
        CK(cudaMemcpyAsync(c.hprev.data(), e.mtp.h_prev, (size_t)H * 2, cudaMemcpyDeviceToHost, e.st));
    } else c.hprev.clear();
    CK(cudaStreamSynchronize(e.st));
}

static void ncx_ckpt_restore(Engine& e, const NcxCkpt& c) {
    size_t off = 0;
    for (auto& l : e.L) {
        if (l.mixer != 1) continue;
        const uint8_t* b = c.blob.data() + off;
        CK(cudaMemcpyAsync(l.gdp.q_conv, b, (size_t)DQ * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.k_conv, b + (size_t)DQ * 6, (size_t)DK * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.v_conv, b + (size_t)(DQ + DK) * 6, (size_t)DV * 6, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.gdp.ssm, b + (size_t)(DQ + DK + DV) * 6, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyHostToDevice, e.st));
        off += ncx_ckpt_layer_bytes();
    }
    if ((e.cur_slot == 0 || e.batch_mtp_k > 0) && e.mtp.loaded && c.mtp_ok && c.hprev.size() == (size_t)H) {
        CK(cudaMemcpyAsync(e.mtp.h_prev, c.hprev.data(), (size_t)H * 2, cudaMemcpyHostToDevice, e.st));
        e.mtp.mpos = (int)c.toks.size() - 1;
        e.mtp.mpos_lo = std::min(e.mtp.mpos, std::max(e.mtp.mpos_lo, e.mtp.ring_max_written - e.mtp.W_mtp));
        e.mtp.anchor_ready = false;
    }
    CK(cudaStreamSynchronize(e.st));
    e.pos = (int)c.toks.size();
    if (!e.slots.empty()) e.slots[(size_t)e.cur_slot].pos = e.pos;
}

static size_t ncx_lcp(const std::vector<int>& a, const std::vector<int>& b, size_t lim) {
    size_t n = std::min(std::min(a.size(), b.size()), lim), i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

// Opt-in host-RAM conversation parking (--conversation-cache-mib): snapshots all live GDP recurrent checkpoints
// (NcxCkpt) and the 8 DSA attention KV layers [0, saved_len) + Fast Partial-MTP INT8 ring so switching chats
// restores any matching checkpoint prefix over PCIe instead of re-prefilling from token 0.
struct NcxParkedConv {
    std::vector<int> toks;
    std::vector<NcxImgSig> imgs;
    std::vector<NcxCkpt> ckpts;
    std::vector<uint8_t> dsa_kv;    // per DSA layer: kc [saved_len, kv_rb], vc [saved_len, kv_rb], ikc [saved_len, IDX_HD * 2]
    std::vector<uint8_t> mtp_ring;  // Fast Partial-MTP bounded INT8 KV ring (kc_i8, vc_i8, ks_f32, vs_f32)
    int saved_len = 0;
    int prompt_len = 0;  // token length of the turn's prompt so thinking-turn follow-ups supersede prior snapshots (#10551)
    int mtp_mpos = 0, mtp_mpos_lo = 0, mtp_ring_max = 0, mtp_w = 0;
    uint64_t used = 0;
    size_t total_bytes() const {
        size_t bytes = dsa_kv.size() + mtp_ring.size() + toks.size() * sizeof(int);
        for (const auto& c : ckpts) bytes += c.blob.size() + c.hprev.size() * 2 + c.toks.size() * sizeof(int);
        return bytes;
    }
};

static size_t ncx_dsa_kv_layer_bytes(const Engine& e, int len) {
    const size_t kv_rb = nc_kv_row_bytes(ATT_HD, e.kv_type);
    return (size_t)len * (2 * kv_rb + (size_t)IDX_HD * 2);
}

static size_t ncx_mtp_ring_bytes(const Engine& e) {
    if (!e.mtp.loaded || !e.mtp.kc_i8 || e.mtp.W_mtp <= 0) return 0;
    return (size_t)e.mtp.W_mtp * ((size_t)ATT_HD * 2 + 8);
}

static size_t ncx_park_need_bytes(const Engine& e, int len, const std::vector<int>& live, const std::vector<NcxImgSig>& live_imgs,
                                  const std::vector<NcxCkpt>& cks) {
    size_t n_dsa = 0;
    for (const auto& l : e.L) if (l.mixer == 2) ++n_dsa;
    size_t bytes = n_dsa * ncx_dsa_kv_layer_bytes(e, len) + (size_t)len * sizeof(int);
    bool has_end = false;
    bool need_mtp = false;
    for (const auto& c : cks) {
        if (c.toks.size() < 16 || c.toks.size() > (size_t)len) continue;
        if (ncx_lcp(c.toks, live, c.toks.size()) < c.toks.size() || !ncx_imgs_match_live(c.imgs, live_imgs)) continue;
        bytes += c.blob.size() + c.hprev.size() * 2 + c.toks.size() * sizeof(int);
        if (c.toks.size() == (size_t)len) has_end = true;
        if (c.mtp_ok) need_mtp = true;
    }
    const bool mtp_valid = e.mtp.loaded && e.mtp.mpos == len - 1 && len > 1;
    if (!has_end) {
        bytes += ncx_ckpt_layer_bytes() * 32 + (size_t)len * sizeof(int);
        if (mtp_valid) { need_mtp = true; bytes += (size_t)H * 2; }
    }
    if (mtp_valid && need_mtp) bytes += ncx_mtp_ring_bytes(e);
    return bytes;
}

static void ncx_park_save(Engine& e, NcxParkedConv& p, const std::vector<int>& live, const std::vector<NcxImgSig>& live_imgs,
                          const std::vector<NcxCkpt>& cks) {
    const int len = e.pos;
    p.saved_len = len;
    p.toks.assign(live.begin(), live.begin() + len);
    p.imgs = live_imgs;
    p.ckpts.clear();
    bool has_end = false;
    for (const auto& c : cks) {
        if (c.toks.size() < 16 || c.toks.size() > (size_t)len) continue;
        if (ncx_lcp(c.toks, p.toks, c.toks.size()) < c.toks.size() || !ncx_imgs_match_live(c.imgs, live_imgs)) continue;
        p.ckpts.push_back(c);
        if (c.toks.size() == (size_t)len) has_end = true;
    }
    if (!has_end) {
        NcxCkpt end_c;
        end_c.toks = p.toks;
        end_c.imgs = live_imgs;
        ncx_ckpt_save(e, end_c);
        p.ckpts.push_back(std::move(end_c));
    }
    size_t n_dsa = 0;
    for (const auto& l : e.L) if (l.mixer == 2) ++n_dsa;
    const size_t kv_rb = nc_kv_row_bytes(ATT_HD, e.kv_type);
    const size_t kc_b = (size_t)len * kv_rb;
    const size_t vc_b = kc_b;
    const size_t ikc_b = (size_t)len * IDX_HD * 2;
    const size_t lb = kc_b + vc_b + ikc_b;
    p.dsa_kv.resize(n_dsa * lb);
    size_t off = 0;
    for (const auto& l : e.L) {
        if (l.mixer != 2) continue;
        uint8_t* b = p.dsa_kv.data() + off;
        CK(cudaMemcpyAsync(b, l.dsa.kc, kc_b, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + kc_b, l.dsa.vc, vc_b, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(b + kc_b + vc_b, l.dsa.ikc, ikc_b, cudaMemcpyDeviceToHost, e.st));
        off += lb;
    }
    const bool mtp_valid = e.mtp.loaded && e.mtp.mpos == len - 1 && len > 1 && e.mtp.kc_i8 != nullptr;
    bool any_mtp = false;
    if (mtp_valid) {
        for (const auto& c : p.ckpts) if (c.mtp_ok) { any_mtp = true; break; }
    } else {
        for (auto& c : p.ckpts) { c.mtp_ok = false; c.hprev.clear(); }
    }
    if (mtp_valid && any_mtp) {
        p.mtp_mpos = e.mtp.mpos;
        p.mtp_mpos_lo = e.mtp.mpos_lo;
        p.mtp_ring_max = e.mtp.ring_max_written;
        p.mtp_w = e.mtp.W_mtp;
        const size_t kb = (size_t)p.mtp_w * ATT_HD;
        const size_t sb = (size_t)p.mtp_w * sizeof(float);
        p.mtp_ring.resize(2 * kb + 2 * sb);
        CK(cudaMemcpyAsync(p.mtp_ring.data(), e.mtp.kc_i8, kb, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(p.mtp_ring.data() + kb, e.mtp.vc_i8, kb, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(p.mtp_ring.data() + 2 * kb, e.mtp.ks_f32, sb, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemcpyAsync(p.mtp_ring.data() + 2 * kb + sb, e.mtp.vs_f32, sb, cudaMemcpyDeviceToHost, e.st));
    } else {
        p.mtp_ring.clear();
        p.mtp_w = 0;
    }
    CK(cudaStreamSynchronize(e.st));
}

static size_t ncx_park_restore(Engine& e, int slot, const NcxParkedConv& p, const NcxCkpt& ck, bool& mtp_restored) {
    const int pc = (int)ck.toks.size();
    e.reset_slot(slot);
    e.ensure_slot_kv(slot, pc);
    e.bind_slot(slot);
    if (e.mtp.loaded) { e.bind_mtp_slot(slot); e.mtp.reset_ring(0); }
    e.kv_ensure(pc);
    const size_t kv_rb = nc_kv_row_bytes(ATT_HD, e.kv_type);
    const size_t saved_kc_b = (size_t)p.saved_len * kv_rb;
    const size_t saved_vc_b = saved_kc_b;
    const size_t saved_ikc_b = (size_t)p.saved_len * IDX_HD * 2;
    const size_t saved_lb = saved_kc_b + saved_vc_b + saved_ikc_b;
    const size_t copy_kc_b = (size_t)pc * kv_rb;
    const size_t copy_vc_b = copy_kc_b;
    const size_t copy_ikc_b = (size_t)pc * IDX_HD * 2;
    size_t h2d_bytes = 0;
    size_t off = 0;
    for (auto& l : e.L) {
        if (l.mixer != 2) continue;
        const uint8_t* b = p.dsa_kv.data() + off;
        CK(cudaMemcpyAsync(l.dsa.kc, b, copy_kc_b, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.dsa.vc, b + saved_kc_b, copy_vc_b, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(l.dsa.ikc, b + saved_kc_b + saved_vc_b, copy_ikc_b, cudaMemcpyHostToDevice, e.st));
        h2d_bytes += copy_kc_b + copy_vc_b + copy_ikc_b;
        off += saved_lb;
    }
    NcxCkpt eff_ck = ck;
    mtp_restored = false;
    if (e.mtp.loaded && ck.mtp_ok && p.mtp_w == e.mtp.W_mtp && !p.mtp_ring.empty() && e.mtp.kc_i8) {
        const size_t kb = (size_t)p.mtp_w * ATT_HD;
        const size_t sb = (size_t)p.mtp_w * sizeof(float);
        CK(cudaMemcpyAsync(e.mtp.kc_i8, p.mtp_ring.data(), kb, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(e.mtp.vc_i8, p.mtp_ring.data() + kb, kb, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(e.mtp.ks_f32, p.mtp_ring.data() + 2 * kb, sb, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(e.mtp.vs_f32, p.mtp_ring.data() + 2 * kb + sb, sb, cudaMemcpyHostToDevice, e.st));
        e.mtp.mpos_lo = p.mtp_mpos_lo;
        e.mtp.ring_max_written = p.mtp_ring_max;
        h2d_bytes += p.mtp_ring.size();
        mtp_restored = true;
    } else {
        eff_ck.mtp_ok = false;
    }
    ncx_ckpt_restore(e, eff_ck);
    h2d_bytes += eff_ck.blob.size() + (eff_ck.mtp_ok ? eff_ck.hprev.size() * 2 : 0);
    return h2d_bytes;
}

static size_t ncx_clone_slot_prefix(Engine& e, int src, int dst, const NcxCkpt& ck, bool& mtp_restored) {
    const int pc = (int)ck.toks.size();
    e.reset_slot(dst);
    e.ensure_slot_kv(dst, pc);
    e.bind_slot(dst);
    if (e.mtp.loaded) { e.bind_mtp_slot(dst); e.mtp.reset_ring(0); }
    const auto& ss = e.slots[(size_t)src];
    const auto& ds = e.slots[(size_t)dst];
    const size_t kv_rb = nc_kv_row_bytes(ATT_HD, e.kv_type);
    const size_t kc_b = (size_t)pc * kv_rb;
    const size_t vc_b = kc_b;
    const size_t ikc_b = (size_t)pc * IDX_HD * 2;
    size_t d2d_bytes = 0;
    for (size_t li = 0; li < e.L.size(); ++li) {
        if (e.L[li].mixer != 2) continue;
        CK(cudaMemcpyAsync(ds.dsa[li].kc, ss.dsa[li].kc, kc_b, cudaMemcpyDeviceToDevice, e.st));
        CK(cudaMemcpyAsync(ds.dsa[li].vc, ss.dsa[li].vc, vc_b, cudaMemcpyDeviceToDevice, e.st));
        CK(cudaMemcpyAsync(ds.dsa[li].ikc, ss.dsa[li].ikc, ikc_b, cudaMemcpyDeviceToDevice, e.st));
        d2d_bytes += kc_b + vc_b + ikc_b;
    }
    NcxCkpt eff_ck = ck;
    const int mpc = pc - 1;
    mtp_restored = false;
    if (e.mtp.loaded && ck.mtp_ok && mpc > 0 && ss.mtp_kc_i8 && ds.mtp_kc_i8 && ss.mtp_mpos >= mpc && e.mtp.W_mtp > 0) {
        const size_t kb = (size_t)e.mtp.W_mtp * ATT_HD;
        const size_t sb = (size_t)e.mtp.W_mtp * sizeof(float);
        CK(cudaMemcpyAsync(ds.mtp_kc_i8, ss.mtp_kc_i8, kb, cudaMemcpyDeviceToDevice, e.st));
        CK(cudaMemcpyAsync(ds.mtp_vc_i8, ss.mtp_vc_i8, kb, cudaMemcpyDeviceToDevice, e.st));
        CK(cudaMemcpyAsync(ds.mtp_ks_f32, ss.mtp_ks_f32, sb, cudaMemcpyDeviceToDevice, e.st));
        CK(cudaMemcpyAsync(ds.mtp_vs_f32, ss.mtp_vs_f32, sb, cudaMemcpyDeviceToDevice, e.st));
        e.mtp.mpos_lo = ss.mtp_mpos_lo;
        e.mtp.ring_max_written = ss.mtp_ring_max_written;
        d2d_bytes += 2 * kb + 2 * sb;
        mtp_restored = true;
    } else {
        eff_ck.mtp_ok = false;
    }
    ncx_ckpt_restore(e, eff_ck);
    return d2d_bytes;
}

// host sampler over the top candidates of one logits row (temperature, top_k, top_p, min_p)
static int ncx_sample(const std::vector<float>& lg, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    const int NC = 512;
    auto safe_lg = [&](int id) -> float {
        const float v = lg[(size_t)id];
        return std::isfinite(v) ? v : -1e30f;
    };
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
    std::partial_sort(idx.begin(), idx.begin() + NC, idx.end(), [&](int a, int b) { return safe_lg(a) > safe_lg(b); });
    int n = NC;
    if (top_k > 0) n = std::min(n, top_k);
    std::vector<double> p((size_t)n);
    const double mx = safe_lg(idx[0]);
    double sum = 0;
    for (int i = 0; i < n; ++i) { p[(size_t)i] = std::exp((safe_lg(idx[(size_t)i]) - mx) / temp); sum += p[(size_t)i]; }
    if (!(sum > 0.0) || !std::isfinite(sum)) return idx[0];
    for (auto& v : p) v /= sum;
    int keep = n;
    if (min_p > 0) { for (int i = 0; i < n; ++i) if (p[(size_t)i] < min_p * p[0]) { keep = i; break; } }
    if (top_p < 1.0f) { double c = 0; for (int i = 0; i < keep; ++i) { c += p[(size_t)i]; if (c >= top_p) { keep = i + 1; break; } } }
    double tot = 0;
    for (int i = 0; i < keep; ++i) tot += p[(size_t)i];
    if (!(tot > 0.0) || !std::isfinite(tot)) return idx[0];
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng), c = 0;
    for (int i = 0; i < keep; ++i) { c += p[(size_t)i]; if (r <= c) return idx[(size_t)i]; }
    return idx[0];
}

static int ncx_sample_cands(ncx::LogitCand* cands, int cnt, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    const int NC = 512;
    const int n_sort = std::min(cnt, (top_k > 0 ? std::min(NC, top_k) : NC));
    if (cnt > n_sort) {
        std::partial_sort(cands, cands + n_sort, cands + cnt, [](const ncx::LogitCand& a, const ncx::LogitCand& b) {
            return a.val > b.val || (a.val == b.val && a.id < b.id);
        });
    } else {
        std::sort(cands, cands + cnt, [](const ncx::LogitCand& a, const ncx::LogitCand& b) {
            return a.val > b.val || (a.val == b.val && a.id < b.id);
        });
    }
    const int n = n_sort;
    double p[512];
    const double mx = cands[0].val;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) { p[i] = std::exp((cands[i].val - mx) / temp); sum += p[i]; }
    if (!(sum > 0.0) || !std::isfinite(sum)) return cands[0].id;
    for (int i = 0; i < n; ++i) p[i] /= sum;
    int keep = n;
    if (min_p > 0.f) { for (int i = 0; i < n; ++i) if (p[i] < (double)min_p * p[0]) { keep = i; break; } }
    if (keep < 1) keep = 1;
    if (top_p < 1.0f) { double c = 0.0; for (int i = 0; i < keep; ++i) { c += p[i]; if (c >= (double)top_p) { keep = i + 1; break; } } }
    double tot = 0.0;
    for (int i = 0; i < keep; ++i) tot += p[i];
    if (!(tot > 0.0) || !std::isfinite(tot)) return cands[0].id;
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng), c = 0.0;
    for (int i = 0; i < keep; ++i) { c += p[i]; if (r <= c) return cands[i].id; }
    return cands[0].id;
}

// GPU-side logit filter (#10659): runs atomics strictly in device VRAM (portable across CUDA & HIP/WDDM) and
// transfers only the surviving candidates instead of 1 MiB + 262k host partial_sort. Falls back losslessly to host on overflow.
static int ncx_sample_gpu_ptr(Engine& e, const float* d_row_logits, std::vector<float>& row, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    static const bool gpu_sample_on = !std::getenv("NCX_GPU_SAMPLE") || std::atoi(std::getenv("NCX_GPU_SAMPLE")) != 0;
    static constexpr int MAX_CAND = 2048;
    static int32_t* h_cnt = nullptr;
    static int32_t* d_cnt = nullptr;
    static ncx::LogitCand* h_cands = nullptr;
    static ncx::LogitCand* d_cands = nullptr;
    static uint32_t* d_hist = nullptr;
    static float* d_cut = nullptr;
    static bool init_ok = false, init_done = false;
    if (gpu_sample_on && !init_done) {
        init_done = true;
        if (cudaMallocHost((void**)&h_cnt, 64) == cudaSuccess &&
            cudaMalloc((void**)&d_cnt, sizeof(int32_t)) == cudaSuccess &&
            cudaMallocHost((void**)&h_cands, (size_t)MAX_CAND * sizeof(ncx::LogitCand)) == cudaSuccess &&
            cudaMalloc((void**)&d_cands, (size_t)MAX_CAND * sizeof(ncx::LogitCand)) == cudaSuccess &&
            cudaMalloc((void**)&d_hist, 256u * sizeof(uint32_t)) == cudaSuccess &&
            cudaMalloc((void**)&d_cut, sizeof(float)) == cudaSuccess) {
            init_ok = true;
        } else {
            (void)cudaGetLastError();
        }
    }
    if (gpu_sample_on && init_ok) {
        nc_argmax_f32(d_row_logits, VOCAB, e.d_amax_id, e.d_amax_val, e.st);
        const float minp_off = (min_p > 0.f) ? (temp * std::log(min_p) - 1e-4f) : -1e30f;
        const float offset = (top_p >= 1.0f && min_p > 0.f)
            ? minp_off
            : (min_p > 0.f ? std::min(minp_off, -16.0f * temp) : -16.0f * temp);
        CK(cudaMemsetAsync(d_cnt, 0, sizeof(int32_t), e.st));
        ncx::launch_filter_logits(d_row_logits, VOCAB, e.d_amax_val, offset, d_cnt, d_cands, MAX_CAND, e.st,
                                  top_k, d_hist, d_cut);
        CK(cudaMemcpyAsync(h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        const int cnt = (int)*h_cnt;
        if (cnt > 0 && cnt <= MAX_CAND) {
            CK(cudaMemcpyAsync(h_cands, d_cands, (size_t)cnt * sizeof(ncx::LogitCand), cudaMemcpyDeviceToHost, e.st));
            CK(cudaStreamSynchronize(e.st));
            return ncx_sample_cands(h_cands, cnt, temp, top_p, min_p, top_k, rng);
        }
    }
    CK(cudaMemcpy(row.data(), d_row_logits, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost));
    return ncx_sample(row, temp, top_p, min_p, top_k, rng);
}

static int ncx_sample_gpu(Engine& e, std::vector<float>& row, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    return ncx_sample_gpu_ptr(e, e.d_logits, row, temp, top_p, min_p, top_k, rng);
}

// host sampler over GPU-extracted top candidates (NCX_SAMPLE_GPU=1, batched BGEN)
static int ncx_sample_cands(const int32_t* ids, const float* vals, int cnt, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    std::vector<int> ord((size_t)cnt);
    for (int i = 0; i < cnt; ++i) ord[(size_t)i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return vals[a] > vals[b]; });
    int n = cnt;
    if (top_k > 0) n = std::min(n, top_k);
    std::vector<double> p((size_t)n);
    const double mx = vals[ord[0]];
    double sum = 0;
    for (int i = 0; i < n; ++i) { p[(size_t)i] = std::exp((vals[ord[(size_t)i]] - mx) / temp); sum += p[(size_t)i]; }
    for (auto& v : p) v /= sum;
    int keep = n;
    if (min_p > 0) { for (int i = 0; i < n; ++i) if (p[(size_t)i] < min_p * p[0]) { keep = i; break; } }
    if (top_p < 1.0f) { double c = 0; for (int i = 0; i < keep; ++i) { c += p[(size_t)i]; if (c >= top_p) { keep = i + 1; break; } } }
    double tot = 0;
    for (int i = 0; i < keep; ++i) tot += p[(size_t)i];
    double r = std::uniform_real_distribution<double>(0.0, tot)(rng), c = 0;
    for (int i = 0; i < keep; ++i) { c += p[(size_t)i]; if (r <= c) return ids[ord[(size_t)i]]; }
    return ids[ord[0]];
}

// Lightweight n-gram history lookup for BGEN batched speculative decode (searches recent 8K tokens for suffix match)
static void ncx_lookup_draft(const std::vector<int>& hist, int next_tok, int k_cap, std::vector<int>& out) {
    out.clear();
    if (k_cap <= 0 || hist.size() < 4) return;
    const int n = (int)hist.size();
    const int t0 = next_tok, t1 = hist[(size_t)(n - 1)], t2 = hist[(size_t)(n - 2)];
    const int lo = std::max(2, n - 8192);
    for (int i = n - 2; i >= lo; --i) {
        if (hist[(size_t)i] == t0 && hist[(size_t)(i - 1)] == t1 && hist[(size_t)(i - 2)] == t2) {
            const int avail = std::min(k_cap, n - 1 - i);
            for (int j = 0; j < avail; ++j) {
                const int dt = hist[(size_t)(i + 1 + j)];
                out.push_back(dt);
                if (dt == 2) break;
            }
            return;
        }
    }
}

static std::string ncx_pct_decode(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == (char)37 && i + 2 < s.size() + 0 && std::isxdigit((unsigned char)s[i + 1]) && std::isxdigit((unsigned char)s[i + 2])) { o.push_back((char)std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16)); i += 2; }
        else o.push_back(s[i]);
    }
    return o;
}

static int run_serve_ncx(Engine& e, int tmax, bool prefix_cache, int max_ckpts, NcxVision* vis,
                         int conv_cache_mib = 0, int conv_cache_slots = 12, int conv_min_tokens = 1024) {
    struct Q {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> cmds;
        bool eof = false;
        // STOP cancels the GEN/BGEN admission it follows; BSTOP <s> cancels active slot s; BYIELD <s> yields long prefill
        std::atomic<uint64_t> stop_for{0};
        std::atomic<uint64_t> byield_for{0};
        std::atomic<int> byield_slot{-1};
        std::atomic<bool> bstop[8];
        Q() { for (int i = 0; i < 8; ++i) bstop[i].store(false); }
    };
    const std::shared_ptr<Q> qp = std::make_shared<Q>();
    Q& q = *qp;
    std::thread rd([qp]() {
        Q& q = *qp;
        uint64_t nq = 0;
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") { q.stop_for.store(nq); continue; }
            if (ln.rfind("BSTOP ", 0) == 0) {
                const int s = std::atoi(ln.c_str() + 6);
                if (s >= 0 && s < 8) q.bstop[s].store(true);
                q.cv.notify_one();
                continue;
            }
            if (ln.rfind("BYIELD ", 0) == 0) {
                const int s = std::atoi(ln.c_str() + 7);
                if (s >= 0 && s < 8) { q.byield_slot.store(s); q.byield_for.store(nq); }
                q.cv.notify_one();
                continue;
            }
            if (ln.rfind("GEN ", 0) == 0 || ln.rfind("BGEN ", 0) == 0) ++nq;
            { std::lock_guard<std::mutex> lk(q.mu); q.cmds.push_back(ln); }
            q.cv.notify_one();
            if (ln == "QUIT" || ln == "EXIT") { q.stop_for.store(UINT64_MAX); break; }
        }
        { std::lock_guard<std::mutex> lk(q.mu); q.eof = true; }
        q.cv.notify_all();
    });
    const bool conv_on = prefix_cache && conv_cache_mib > 0;
    if (conv_on) {
        conv_cache_slots = std::max(1, conv_cache_slots);
        conv_min_tokens = std::max(16, conv_min_tokens);
        std::fprintf(stderr, "[ncx] serve: host-RAM conversation cache ON (%d MiB, %d slots, min %d tokens)\n",
                     conv_cache_mib, conv_cache_slots, conv_min_tokens);
    }
    const std::string batch_info = e.batch_slots >= 2 ? (" batch_slots=" + std::to_string(e.batch_slots)) : std::string();
    std::printf("INFO engine=ncx-serve-0 arch=nemochonk backend=cuda gpus=1 blocks=44 vocab=%d chunk=%d vram_experts=%d/%d expert_slots=%d experts=%d "
                "expert_cache_mib=%d mtp=%d images=%d prefix_cache=%d conversation_cache_mib=%d conversation_cache_slots=%d%s\n",
                VOCAB, tmax, e.tier.full ? (int)e.pack.experts.size() : e.tier.nslots, (int)e.pack.experts.size(), e.tier.full ? (int)e.pack.experts.size() : e.tier.nslots,
                (int)e.pack.experts.size(), 0, e.mtp.loaded ? 1 : 0, vis ? 1 : 0, prefix_cache ? 1 : 0,
                conv_on ? conv_cache_mib : 0, conv_on ? conv_cache_slots : 0, batch_info.c_str());
    std::printf("READY %d stop\n", e.max_ctx);
    std::fflush(stdout);

    const int nslots = std::max(1, e.batch_slots);
    if (nslots >= 2 && e.batch_mtp_k > 0) e.setup_batch_commit();
    std::vector<std::vector<NcxCkpt>> slot_cks((size_t)nslots);
    std::vector<std::vector<int>> slot_live((size_t)nslots);
    std::vector<std::vector<NcxImgSig>> slot_live_imgs((size_t)nslots);
    int live_prompt_len = 0;  // prompt length of the live conversation's most recent turn (#10551)
    uint64_t clock = 0;
    const size_t conv_cache_bytes = conv_on ? (size_t)conv_cache_mib * 1048576ull : 0ull;
    std::vector<std::unique_ptr<NcxParkedConv>> parked;
    size_t parked_bytes = 0;
    uint64_t park_clock = 0, park_evictions = 0;
    for (int s = 0; s < nslots; ++s) e.reset_slot(s);
    e.bind_slot(0);
    if (e.mtp.loaded) { e.bind_mtp_slot(0); e.mtp.reset_ring(0); }
    std::vector<float> row(VOCAB);

    auto prune_slot = [&](int s) {
        auto& cks = slot_cks[(size_t)s];
        const auto& live = slot_live[(size_t)s];
        const auto& live_imgs = slot_live_imgs[(size_t)s];
        for (size_t i = 0; i < cks.size();) {
            if (ncx_lcp(cks[i].toks, live, cks[i].toks.size()) < cks[i].toks.size() || !ncx_imgs_match_live(cks[i].imgs, live_imgs))
                cks.erase(cks.begin() + (long)i);
            else ++i;
        }
    };
    auto imgs_at_pos_slot = [&](int s, size_t pos_lim, std::vector<NcxImgSig>& out_imgs) -> bool {
        out_imgs.clear();
        const auto& live = slot_live[(size_t)s];
        const auto& live_imgs = slot_live_imgs[(size_t)s];
        size_t n10 = 0;
        for (size_t i = 0; i < pos_lim; ++i) n10 += (live[i] == 10);
        if (n10 == 0) return true;
        size_t acc = 0;
        for (const auto& im : live_imgs) {
            if (acc >= n10) break;
            acc += (size_t)im.n_tokens;
            out_imgs.push_back(im);
        }
        return acc == n10;
    };
    auto park_live_slot = [&](int s, const NcxParkedConv* protect = nullptr) {
        auto& cks = slot_cks[(size_t)s];
        const auto& live = slot_live[(size_t)s];
        if (!conv_on || e.pos < conv_min_tokens || live.size() < (size_t)e.pos) return;
        std::vector<NcxImgSig> cur_imgs;
        if (!imgs_at_pos_slot(s, (size_t)e.pos, cur_imgs)) return;
        const size_t len = (size_t)e.pos;
        for (auto& pp : parked) {
            if (pp->toks.size() == len && ncx_lcp(pp->toks, live, len) == len &&
                pp->imgs.size() == cur_imgs.size() && ncx_imgs_match_live(pp->imgs, cur_imgs)) {
                pp->used = ++park_clock;
                return;
            }
        }
        // Drop any superseded snapshot of the same conversation (strict prefix of full toks OR strict prefix of its prompt_len
        // when the prior turn ended with a thinking block that follow-up turns stripped, #10551; never evict `protect`).
        for (size_t i = 0; i < parked.size();) {
            const bool strict_full = parked[i]->toks.size() < len &&
                                     ncx_lcp(parked[i]->toks, live, parked[i]->toks.size()) == parked[i]->toks.size();
            const size_t plen = (parked[i]->prompt_len > 0) ? (size_t)parked[i]->prompt_len : 0;
            const bool strict_prompt = plen > 0 && plen < len && plen <= parked[i]->toks.size() &&
                                       ncx_lcp(parked[i]->toks, live, plen) == plen;
            if (parked[i].get() != protect && (strict_full || strict_prompt) &&
                ncx_imgs_match_live(parked[i]->imgs, cur_imgs)) {
                parked_bytes -= parked[i]->total_bytes();
                parked.erase(parked.begin() + (long)i);
            } else {
                ++i;
            }
        }
        const size_t need = ncx_park_need_bytes(e, e.pos, live, cur_imgs, cks);
        if (need > conv_cache_bytes) return;
        while ((int)parked.size() >= conv_cache_slots || parked_bytes + need > conv_cache_bytes) {
            size_t victim = parked.size();
            for (size_t i = 0; i < parked.size(); ++i) {
                if (parked[i].get() == protect) continue;
                if (victim == parked.size() || parked[i]->used < parked[victim]->used) victim = i;
            }
            if (victim == parked.size()) return;
            parked_bytes -= parked[victim]->total_bytes();
            parked.erase(parked.begin() + (long)victim);
            ++park_evictions;
        }
        const double tp0 = now_s();
        std::unique_ptr<NcxParkedConv> p(new NcxParkedConv());
        ncx_park_save(e, *p, live, cur_imgs, cks);
        p->prompt_len = (live_prompt_len > 0 && (size_t)live_prompt_len <= len) ? live_prompt_len : (int)len;
        p->used = ++park_clock;
        const size_t pb = p->total_bytes();
        const size_t n_ck = p->ckpts.size();
        parked_bytes += pb;
        parked.push_back(std::move(p));
        std::fprintf(stderr, "[ncx] conv-cache: parked slot %d (%d tokens, %zu ckpts, %.1f MiB) in %.1f ms; slots=%zu/%d used=%.1f/%d MiB evictions=%llu\n",
                     s, (int)len, n_ck, pb / 1048576.0, (now_s() - tp0) * 1000.0, parked.size(), conv_cache_slots,
                     parked_bytes / 1048576.0, conv_cache_mib, (unsigned long long)park_evictions);
    };
    auto add_ckpt_slot = [&](int s) {
        auto& cks = slot_cks[(size_t)s];
        const auto& live = slot_live[(size_t)s];
        if (!prefix_cache || e.pos < 16 || live.size() < (size_t)e.pos) return;
        std::vector<NcxImgSig> c_imgs;
        if (!imgs_at_pos_slot(s, (size_t)e.pos, c_imgs)) return;
        for (auto& c : cks) {
            if (c.toks.size() == (size_t)e.pos && ncx_lcp(c.toks, live, c.toks.size()) == c.toks.size() &&
                c.imgs.size() == c_imgs.size() && ncx_imgs_match_live(c.imgs, c_imgs)) {
                c.used = ++clock;
                return;
            }
        }
        if ((int)cks.size() >= max_ckpts) {
            size_t v = 0;
            for (size_t i = 1; i < cks.size(); ++i) if (cks[i].used < cks[v].used) v = i;
            cks.erase(cks.begin() + (long)v);
        }
        NcxCkpt c;
        c.toks.assign(live.begin(), live.begin() + e.pos);
        c.imgs = std::move(c_imgs);
        ncx_ckpt_save(e, c);
        c.used = ++clock;
        cks.push_back(std::move(c));
    };

    struct ActiveSlot {
        bool active = false;
        int max_new = 0;
        int gen_cnt = 0;
        int next_tok = -1;
        float temp = 0.f, top_p = 1.f, min_p = 0.005f;
        int top_k = 0;
        std::mt19937_64 rng;
        double tg0 = 0.0;
        unsigned long long drafted = 0, accepted = 0;
    };
    std::vector<ActiveSlot> act((size_t)nslots);
    auto any_active = [&]() -> bool {
        for (int s = 0; s < nslots; ++s) if (act[(size_t)s].active) return true;
        return false;
    };

    auto step_active_slots = [&]() {
        std::vector<int> sids, in_toks;
        sids.reserve((size_t)nslots);
        in_toks.reserve((size_t)nslots);
        for (int s = 0; s < nslots; ++s) {
            if (!act[(size_t)s].active) continue;
            if (q.bstop[s].load()) {
                e.bind_slot(s);
                if (e.mtp.loaded) e.bind_mtp_slot(s);
                add_ckpt_slot(s);
                const double tg_ms = (now_s() - act[(size_t)s].tg0) * 1000.0;
                if (act[(size_t)s].drafted > 0)
                    std::printf("BDONE %d %d cancel %.2f drafts=%llu:%llu\n", s, act[(size_t)s].gen_cnt, tg_ms, act[(size_t)s].drafted, act[(size_t)s].accepted);
                else
                    std::printf("BDONE %d %d cancel %.2f\n", s, act[(size_t)s].gen_cnt, tg_ms);
                act[(size_t)s].active = false;
                q.bstop[s].store(false);
                continue;
            }
            sids.push_back(s);
            in_toks.push_back(act[(size_t)s].next_tok);
        }
        if (sids.empty()) { std::fflush(stdout); return; }
        const int B = (int)sids.size();
        static const bool b_gpu_cands = std::getenv("NCX_SAMPLE_GPU") && std::atoi(std::getenv("NCX_SAMPLE_GPU")) != 0;
        static const bool b_spec_sampled = std::getenv("NCX_SPEC_SAMPLED") && std::atoi(std::getenv("NCX_SPEC_SAMPLED")) != 0;
        bool use_bmtp = (e.batch_mtp_k > 0);
        if (use_bmtp) {
            bool any_elig = false;
            for (int b = 0; b < B; ++b) {
                const int s = sids[(size_t)b];
                const auto& as = act[(size_t)s];
                if ((as.temp <= 0.f || (b_spec_sampled && b_gpu_cands)) && as.gen_cnt + 1 < as.max_new &&
                    e.slots[(size_t)s].pos + 2 < e.max_ctx && e.slots[(size_t)s].d_gdp_commit) {
                    any_elig = true;
                    break;
                }
            }
            use_bmtp = any_elig;
        }
        if (use_bmtp) {
            std::vector<int> pos0((size_t)B), slot_lens((size_t)B), v_toks;
            std::vector<std::vector<int>> drafts((size_t)B);
            for (int b = 0; b < B; ++b) {
                const int s = sids[(size_t)b];
                auto& as = act[(size_t)s];
                pos0[(size_t)b] = e.slots[(size_t)s].pos;
                // Keep total verified rows T_tot <= NCX_BATCH_VERIFY_MAX_T (default HIST_SLOTS=8 for fastest dp4a/gemv_dm decode; override up to 16)
                static const int batch_verify_max_t = std::getenv("NCX_BATCH_VERIFY_MAX_T")
                    ? std::max(8, std::min(ncx::PeerExperts::kDirectMaxT, std::atoi(std::getenv("NCX_BATCH_VERIFY_MAX_T"))))
                    : HIST_SLOTS;
                const int k_win = (B >= 2) ? std::max(0, (batch_verify_max_t / B) - 1) : e.batch_mtp_k;
                const int k_cap = std::min(std::min(e.batch_mtp_k, k_win), std::min(as.max_new - as.gen_cnt - 1, e.max_ctx - pos0[(size_t)b] - 2));
                if ((as.temp <= 0.f || (b_spec_sampled && b_gpu_cands)) && k_cap >= 1 && e.slots[(size_t)s].d_gdp_commit) {
                    ncx_lookup_draft(slot_live[(size_t)s], as.next_tok, k_cap, drafts[(size_t)b]);
                    if (!drafts[(size_t)b].empty()) {
                        if (e.slots[(size_t)s].mtp_live && e.mtp.loaded) {
                            e.bind_mtp_slot(s);
                            mtp_kv_only(e, &as.next_tok, e.mtp.h_prev, 1, false);
                        }
                    } else if (e.slots[(size_t)s].mtp_live && e.mtp.loaded) {
                        e.bind_mtp_slot(s);
                        const int p0 = e.mtp.mpos;
                        ncx::MtpProxyResult pr = e.mtp_draft_step(&as.next_tok, p0, 0);
                        e.mtp.mpos = p0 + 1;
                        drafts[(size_t)b].push_back(pr.tok);
                        for (int d = 1; d < k_cap; ++d) {
                            if (drafts[(size_t)b].back() == 2 || pr.prob < e.mtp.dcut) break;
                            int pt = drafts[(size_t)b].back();
                            pr = e.mtp_draft_step(&pt, e.mtp.mpos + (d - 1), d + 1);
                            drafts[(size_t)b].push_back(pr.tok);
                        }
                    }
                } else if (e.slots[(size_t)s].mtp_live && e.mtp.loaded) {
                    e.bind_mtp_slot(s);
                    mtp_kv_only(e, &as.next_tok, e.mtp.h_prev, 1, false);
                }
                v_toks.push_back(as.next_tok);
                for (int dt : drafts[(size_t)b]) v_toks.push_back(dt);
                slot_lens[(size_t)b] = 1 + (int)drafts[(size_t)b].size();
                as.drafted += (unsigned long long)drafts[(size_t)b].size();
            }
            const int T_tot = (int)v_toks.size();
            e.record_hist = true;
            e.forward_batch_var(v_toks.data(), T_tot, sids.data(), slot_lens.data(), B);
            e.record_hist = false;
            e.logits(0, T_tot);
            std::vector<int> am((size_t)T_tot);
            e.argmax_rows(T_tot, am.data());
            float max_temp = 0.f;
            for (int b = 0; b < B; ++b) max_temp = std::max(max_temp, act[(size_t)sids[(size_t)b]].temp);
            if (max_temp > 0.f && b_gpu_cands) e.row_cands(T_tot, 20.f * std::max(max_temp, 0.05f), true);
            int row_off = 0;
            for (int b = 0; b < B; ++b) {
                const int s = sids[(size_t)b];
                auto& as = act[(size_t)s];
                const int Lb = slot_lens[(size_t)b];
                const int Kb = (int)drafts[(size_t)b].size();
                if (as.temp > 0.f) {
                    for (int j = 0; j <= Kb; ++j) {
                        const int r = row_off + j;
                        if (b_gpu_cands && e.h_cand_cnt[(size_t)r] >= 1 && e.h_cand_cnt[(size_t)r] <= Engine::CAND_CAP) {
                            am[(size_t)r] = ncx_sample_cands(e.h_cand_ids.data() + (size_t)r * Engine::CAND_CAP,
                                                             e.h_cand_val.data() + (size_t)r * Engine::CAND_CAP,
                                                             e.h_cand_cnt[(size_t)r], as.temp, as.top_p, as.min_p, as.top_k, as.rng);
                        } else {
                            CK(cudaMemcpy(row.data(), e.d_logits + (size_t)r * VOCAB, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost));
                            am[(size_t)r] = ncx_sample(row, as.temp, as.top_p, as.min_p, as.top_k, as.rng);
                        }
                        if (j < Kb && am[(size_t)r] != drafts[(size_t)b][(size_t)j]) break;
                    }
                }
                int n_acc = 0;
                while (n_acc < Kb && am[(size_t)(row_off + n_acc)] == drafts[(size_t)b][(size_t)n_acc]) ++n_acc;
                for (int j = 0; j < n_acc; ++j) if (drafts[(size_t)b][(size_t)j] == 2) { n_acc = j; break; }
                const int rem_budget = std::max(1, as.max_new - as.gen_cnt);
                if (n_acc > rem_budget - 1) n_acc = std::max(0, rem_budget - 1);
                as.accepted += (unsigned long long)n_acc;
                if (e.slots[(size_t)s].d_gdp_commit)
                    ncx::launch_gdp_commit(e.slots[(size_t)s].d_gdp_commit, e.slots[(size_t)s].n_gdp_commit, n_acc + 1, GDP_HEADS, -1e30f, e.st);
                e.slots[(size_t)s].pos = pos0[(size_t)b] + n_acc + 1;
                if (e.cur_slot == s) e.pos = e.slots[(size_t)s].pos;
                slot_live[(size_t)s].push_back(as.next_tok);
                for (int j = 0; j < n_acc; ++j) slot_live[(size_t)s].push_back(drafts[(size_t)b][(size_t)j]);
                bool finished = false;
                const char* fin = "length";
                std::vector<int> newly_emitted;
                for (int j = 0; j < n_acc && !finished; ++j) {
                    const int tok = drafts[(size_t)b][(size_t)j];
                    as.gen_cnt += 1;
                    newly_emitted.push_back(tok);
                    std::printf("BT %d %d\n", s, tok);
                    if (tok == 2) { finished = true; fin = "stop"; }
                    else if (as.gen_cnt >= as.max_new) { finished = true; fin = "length"; }
                }
                const int bonus = am[(size_t)(row_off + n_acc)];
                if (!finished) {
                    as.gen_cnt += 1;
                    newly_emitted.push_back(bonus);
                    std::printf("BT %d %d\n", s, bonus);
                    if (bonus == 2) { finished = true; fin = "stop"; }
                    else if (q.bstop[s].load()) { finished = true; fin = "cancel"; }
                    else if (as.gen_cnt >= as.max_new || e.slots[(size_t)s].pos + 1 >= e.max_ctx) { finished = true; fin = "length"; }
                }
                // Always keep per-slot INT8 MTP ring synced even on BDONE so saved checkpoints stay mtp_ok=true
                if (e.slots[(size_t)s].mtp_live && e.mtp.loaded) {
                    e.bind_mtp_slot(s);
                    if (n_acc > 0) mtp_kv_only(e, drafts[(size_t)b].data(), e.d_final_h + (size_t)row_off * H, n_acc, false);
                    CK(cudaMemcpyAsync(e.mtp.h_prev, e.d_final_h + (size_t)(row_off + n_acc) * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
                    if (!newly_emitted.empty()) e.mtp_note_tokens(newly_emitted.data(), (int)newly_emitted.size());
                }
                if (finished) {
                    e.bind_slot(s);
                    if (e.mtp.loaded) e.bind_mtp_slot(s);
                    add_ckpt_slot(s);
                    const double tg_ms = (now_s() - as.tg0) * 1000.0;
                    if (as.drafted > 0)
                        std::printf("BDONE %d %d %s %.2f drafts=%llu:%llu\n", s, as.gen_cnt, fin, tg_ms, as.drafted, as.accepted);
                    else
                        std::printf("BDONE %d %d %s %.2f\n", s, as.gen_cnt, fin, tg_ms);
                    as.active = false;
                    q.bstop[s].store(false);
                } else {
                    as.next_tok = bonus;
                }
                row_off += Lb;
            }
            std::fflush(stdout);
            return;
        }
        e.forward_batch(in_toks.data(), sids.data(), B);
        for (int b = 0; b < B; ++b) slot_live[(size_t)sids[(size_t)b]].push_back(in_toks[(size_t)b]);
        e.logits(0, B);
        bool all_greedy = true;
        for (int b = 0; b < B; ++b) if (act[(size_t)sids[(size_t)b]].temp > 0.f) { all_greedy = false; break; }
        std::vector<int> am((size_t)B);
        e.argmax_rows(B, am.data());
        if (!all_greedy) {
            float max_temp = 0.f;
            for (int b = 0; b < B; ++b) max_temp = std::max(max_temp, act[(size_t)sids[(size_t)b]].temp);
            if (max_temp > 0.f && b_gpu_cands) e.row_cands(B, 20.f * std::max(max_temp, 0.05f), true);
            for (int b = 0; b < B; ++b) {
                auto& as = act[(size_t)sids[(size_t)b]];
                if (as.temp > 0.f) {
                    if (b_gpu_cands && e.h_cand_cnt[(size_t)b] >= 1 && e.h_cand_cnt[(size_t)b] <= Engine::CAND_CAP) {
                        am[(size_t)b] = ncx_sample_cands(e.h_cand_ids.data() + (size_t)b * Engine::CAND_CAP,
                                                         e.h_cand_val.data() + (size_t)b * Engine::CAND_CAP,
                                                         e.h_cand_cnt[(size_t)b], as.temp, as.top_p, as.min_p, as.top_k, as.rng);
                    } else {
                        CK(cudaMemcpy(row.data(), e.d_logits + (size_t)b * VOCAB, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost));
                        am[(size_t)b] = ncx_sample(row, as.temp, as.top_p, as.min_p, as.top_k, as.rng);
                    }
                }
            }
        }
        for (int b = 0; b < B; ++b) {
            const int s = sids[(size_t)b];
            auto& as = act[(size_t)s];
            const int tok = am[(size_t)b];
            as.gen_cnt += 1;
            std::printf("BT %d %d\n", s, tok);
            const bool is_eos = (tok == 2);
            const bool is_cancel = q.bstop[s].load();
            const bool is_len = (as.gen_cnt >= as.max_new) || (e.slots[(size_t)s].pos + 1 >= e.max_ctx);
            if (is_eos || is_cancel || is_len) {
                const char* fin = is_eos ? "stop" : is_cancel ? "cancel" : "length";
                e.bind_slot(s);
                if (e.mtp.loaded) e.bind_mtp_slot(s);
                add_ckpt_slot(s);
                const double tg_ms = (now_s() - as.tg0) * 1000.0;
                std::printf("BDONE %d %d %s %.2f\n", s, as.gen_cnt, fin, tg_ms);
                as.active = false;
                q.bstop[s].store(false);
            } else {
                as.next_tok = tok;
            }
        }
        std::fflush(stdout);
    };

    uint64_t gen_seq = 0;
    for (;;) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(q.mu);
            if (!any_active()) {
                q.cv.wait(lk, [&]() { return !q.cmds.empty() || q.eof; });
                if (q.cmds.empty()) break;
            }
            if (!q.cmds.empty()) {
                line = q.cmds.front();
                q.cmds.pop_front();
            } else if (q.eof && !any_active()) {
                break;
            }
        }
        if (line.empty() && any_active()) {
            step_active_slots();
            continue;
        }
        if (line == "QUIT" || line == "EXIT") break;
        const bool is_bgen = (line.rfind("BGEN ", 0) == 0);
        if (!is_bgen && line.rfind("GEN ", 0) != 0) continue;
        const uint64_t gen_no = ++gen_seq;
        auto stop_req = [&]() { return q.stop_for.load() >= gen_no; };
        auto yield_req = [&]() { return q.byield_for.load() >= gen_no; };
        std::istringstream iss(line.substr(is_bgen ? 5 : 4));
        int slot = 0;
        if (is_bgen) {
            std::string sls;
            if (!(iss >> sls)) { std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", e.batch_slots); std::fflush(stdout); continue; }
            slot = std::atoi(sls.c_str());
            if (e.batch_slots < 2 || slot < 0 || slot >= e.batch_slots || act[(size_t)slot].active) {
                std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", e.batch_slots);
                std::fflush(stdout);
                continue;
            }
            q.bstop[slot].store(false);
        }
        int max_new = 128;
        std::string mn;
        if (!(iss >> mn)) { std::printf("%s\n", is_bgen ? "ERR BGEN: invalid_max_new" : "ERR invalid_max_new"); std::fflush(stdout); continue; }
        max_new = std::max(0, std::atoi(mn.c_str()));
        float temp = 0.f, top_p = 1.f, min_p = 0.005f;
        int top_k = 0;
        uint64_t seed = 42;
        bool prefill_only = false;
        std::vector<std::string> image_paths;
        std::string tok, csv, predcsv;
        while (iss >> tok) {
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) { csv = tok; continue; }
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            if (k == "temperature" || k == "temp") temp = (float)std::atof(v.c_str());
            else if (k == "top_p") top_p = (float)std::atof(v.c_str());
            else if (k == "min_p") min_p = (float)std::atof(v.c_str());
            else if (k == "top_k") top_k = std::atoi(v.c_str());
            else if (k == "seed") seed = (uint64_t)std::strtoull(v.c_str(), nullptr, 10);
            else if (k == "prefill") prefill_only = std::atoi(v.c_str()) != 0;
            else if (k == "image") image_paths.push_back(ncx_pct_decode(v));
            else if (k == "predict") predcsv = v;
        }
        if (prefill_only) max_new = 0;
        std::vector<int> ids;
        {
            const char* p = csv.c_str();
            char* endp = nullptr;
            while (*p) {
                long v = std::strtol(p, &endp, 10);
                if (endp == p) { ids.clear(); break; }
                ids.push_back((int)v);
                p = endp;
                if (*p == ',') ++p;
            }
        }
        if (ids.empty()) { std::printf("ERR empty_prompt\n"); std::fflush(stdout); continue; }
        {
            bool bad = false;
            for (int t : ids) if (t < 0 || t >= VOCAB) { bad = true; break; }
            if (bad) { std::printf("ERR bad_token\n"); std::fflush(stdout); continue; }
        }
        if ((int)ids.size() >= e.max_ctx) { std::printf("ERR prompt_exceeds_ctx\n"); std::fflush(stdout); continue; }
        std::mt19937_64 rng(seed);
        const uint64_t h0 = e.tier.hits, m0 = e.tier.misses;
        e.bind_slot(slot);
        if (e.mtp.loaded) e.bind_mtp_slot(slot);
        auto& cks = slot_cks[(size_t)slot];
        auto& live = slot_live[(size_t)slot];
        auto& live_imgs = slot_live_imgs[(size_t)slot];
        auto prune = [&]() { prune_slot(slot); };
        auto add_ckpt = [&]() { add_ckpt_slot(slot); };

        // ---- choose checkpoint to resume from (own slot, peer VRAM slot-clone, or host-RAM parked conv) ----
        int reused = 0;
        const NcxCkpt* best = nullptr;
        int best_peer_slot = -1;
        const NcxCkpt* best_peer_ckpt = nullptr;
        NcxParkedConv* best_parked = nullptr;
        const NcxCkpt* best_parked_ckpt = nullptr;
        const bool has_img = !image_paths.empty();
        e.img_active = false;
        std::vector<uint64_t> req_img_h, req_img_b;
        if (has_img) {
            if (!vis) { std::printf("ERR images_not_enabled (start with --vision PACK)\n"); std::fflush(stdout); continue; }
            req_img_h.resize(image_paths.size(), 0);
            req_img_b.resize(image_paths.size(), 0);
            for (size_t k = 0; k < image_paths.size(); ++k) {
                if (!ncx_hash_file(image_paths[k], req_img_h[k], req_img_b[k])) {
                    req_img_h[k] = 0;
                    req_img_b[k] = 0;
                }
            }
        }
        if (prefix_cache) {
            for (auto& c : cks) {
                const size_t pc = c.toks.size();
                if (pc >= ids.size()) continue;
                if (ncx_lcp(c.toks, ids, pc) < pc) continue;
                if (!ncx_imgs_prefix_match(c.imgs, req_img_h, req_img_b)) continue;
                if (!best || pc > best->toks.size()) best = &c;
            }
            for (int j = 0; j < nslots; ++j) {
                if (j == slot) continue;
                const auto& jlive = slot_live[(size_t)j];
                const auto& jimgs = slot_live_imgs[(size_t)j];
                const int jpos = (e.cur_slot == j) ? e.pos : e.slots[(size_t)j].pos;
                for (auto& c : slot_cks[(size_t)j]) {
                    const size_t pc = c.toks.size();
                    if (pc >= ids.size() || pc > (size_t)jpos || pc > jlive.size()) continue;
                    if (ncx_lcp(c.toks, jlive, pc) < pc || !ncx_imgs_match_live(c.imgs, jimgs)) continue;
                    if (ncx_lcp(c.toks, ids, pc) < pc) continue;
                    if (!ncx_imgs_prefix_match(c.imgs, req_img_h, req_img_b)) continue;
                    if (!best_peer_ckpt || pc > best_peer_ckpt->toks.size()) {
                        best_peer_slot = j;
                        best_peer_ckpt = &c;
                    }
                }
            }
            if (conv_on) {
                for (auto& pp : parked) {
                    for (auto& c : pp->ckpts) {
                        const size_t pc = c.toks.size();
                        if (pc >= ids.size()) continue;
                        if (ncx_lcp(c.toks, ids, pc) < pc) continue;
                        if (!ncx_imgs_prefix_match(c.imgs, req_img_h, req_img_b)) continue;
                        if (!best_parked_ckpt || pc > best_parked_ckpt->toks.size()) {
                            best_parked = pp.get();
                            best_parked_ckpt = &c;
                        }
                    }
                }
            }
        }
        const size_t len_own = best ? best->toks.size() : 0;
        const size_t len_peer = best_peer_ckpt ? best_peer_ckpt->toks.size() : 0;
        const size_t len_park = best_parked_ckpt ? best_parked_ckpt->toks.size() : 0;
        const bool use_peer = (len_peer > len_own && len_peer >= len_park);
        const bool use_parked = (!use_peer && best_parked && best_parked_ckpt && len_park > len_own);
        const NcxCkpt* chosen = use_peer ? best_peer_ckpt : (use_parked ? best_parked_ckpt : best);
        const size_t chosen_pc = chosen ? chosen->toks.size() : 0;
        std::vector<NcxImgSig> new_live_imgs;
        bool has_new_img_tokens = false;
        if (has_img) {
            const size_t img_skip = chosen ? chosen->imgs.size() : 0;
            if (chosen) new_live_imgs = chosen->imgs;
            std::vector<uint16_t> all;
            size_t total_new = 0;
            bool bad = false;
            for (size_t k = img_skip; k < image_paths.size(); ++k) {
                std::vector<float> chw;
                int ih = 0, iw = 0, gh = 0, gw = 0;
                std::string verr;
                std::vector<uint16_t> emb;
                try {
                    if (!ncx_load_image_rgb(image_paths[k], 0, 0, chw, &ih, &iw) || !vis->encode(chw.data(), ih, iw, emb, gh, gw, verr)) {
                        std::printf("ERR image_failed %s\n", verr.c_str());
                        bad = true;
                        break;
                    }
                } catch (const std::bad_alloc&) {
                    std::printf("ERR image_failed out_of_memory\n");
                    bad = true;
                    break;
                } catch (const std::exception& ex) {
                    std::printf("ERR image_failed %s\n", ex.what());
                    bad = true;
                    break;
                }
                const int nt = gh * gw;
                total_new += (size_t)nt;
                all.insert(all.end(), emb.begin(), emb.end());
                new_live_imgs.push_back(NcxImgSig{req_img_h[k], req_img_b[k], nt});
            }
            if (bad) { std::fflush(stdout); continue; }
            size_t n10_tail = 0;
            for (size_t i = chosen_pc; i < ids.size(); ++i) n10_tail += (ids[i] == 10);
            if (n10_tail != total_new) {
                std::printf("ERR image_token_count %zu placeholders vs %zu image tokens\n", n10_tail, total_new);
                std::fflush(stdout);
                continue;
            }
            e.img_emb.swap(all);
            e.img_count = total_new;
            e.img_next = 0;
            has_new_img_tokens = (total_new > 0);
            e.img_active = has_new_img_tokens;
        }
        const double t0 = now_s();
        static const bool mtp_on_img = !std::getenv("NCX_MTP_IMG") || std::atoi(std::getenv("NCX_MTP_IMG")) != 0;
        const bool slot_mtp_ok = e.mtp.loaded && (slot == 0 || e.batch_mtp_k > 0) && (g_serve_spec || e.batch_mtp_k > 0) && (mtp_on_img || !has_new_img_tokens);
        bool mtp_live = slot_mtp_ok;
        bool have_prev = false;
        if (use_peer) {
            park_live_slot(slot);
            const NcxCkpt peer_ck = *best_peer_ckpt;
            const int src_slot = best_peer_slot;
            if (!peer_ck.mtp_ok) mtp_live = false;
            have_prev = true;
            const double tc0 = now_s();
            bool mtp_restored = false;
            const size_t d2d_bytes = ncx_clone_slot_prefix(e, src_slot, slot, peer_ck, mtp_restored);
            if (!mtp_restored) mtp_live = false;
            reused = (int)peer_ck.toks.size();
            live = peer_ck.toks;
            live_imgs = new_live_imgs;
            cks.clear();
            for (const auto& c : slot_cks[(size_t)src_slot]) {
                if (c.toks.size() <= (size_t)reused && ncx_lcp(c.toks, live, c.toks.size()) == c.toks.size() &&
                    ncx_imgs_match_live(c.imgs, live_imgs)) {
                    NcxCkpt copy = c;
                    copy.used = ++clock;
                    cks.push_back(std::move(copy));
                }
            }
            while ((int)cks.size() > max_ckpts) {
                size_t v = 0;
                for (size_t i = 1; i < cks.size(); ++i) if (cks[i].toks.size() < cks[v].toks.size()) v = i;
                cks.erase(cks.begin() + (long)v);
            }
            std::fprintf(stderr, "[ncx] slot-clone: slot %d -> slot %d (%d tokens, %.1f MiB D2D) in %.1f ms\n",
                         src_slot, slot, reused, d2d_bytes / 1048576.0, (now_s() - tc0) * 1000.0);
            std::printf("RESUME %d\n", reused);
        } else if (use_parked) {
            best_parked->used = ++park_clock;
            park_live_slot(slot, best_parked);
            if (!best_parked_ckpt->mtp_ok) mtp_live = false;
            have_prev = true;
            const double tr0 = now_s();
            bool mtp_restored = false;
            const size_t h2d_bytes = ncx_park_restore(e, slot, *best_parked, *best_parked_ckpt, mtp_restored);
            if (!mtp_restored) mtp_live = false;
            reused = (int)best_parked_ckpt->toks.size();
            live = best_parked_ckpt->toks;
            live_imgs = new_live_imgs;
            cks.clear();
            for (const auto& c : best_parked->ckpts) {
                if (c.toks.size() <= (size_t)reused && ncx_lcp(c.toks, live, c.toks.size()) == c.toks.size() &&
                    ncx_imgs_match_live(c.imgs, live_imgs)) {
                    NcxCkpt copy = c;
                    copy.used = ++clock;
                    cks.push_back(std::move(copy));
                }
            }
            while ((int)cks.size() > max_ckpts) {
                size_t v = 0;
                for (size_t i = 1; i < cks.size(); ++i) if (cks[i].toks.size() < cks[v].toks.size()) v = i;
                cks.erase(cks.begin() + (long)v);
            }
            std::fprintf(stderr, "[ncx] conv-cache: restored slot %d (%d tokens, %.1f MiB H2D) in %.1f ms\n",
                         slot, reused, h2d_bytes / 1048576.0, (now_s() - tr0) * 1000.0);
            std::printf("RESUME %d\n", reused);
        } else if (best) {
            if (conv_on && live.size() > best->toks.size() && (int)(live.size() - ncx_lcp(live, ids, live.size())) >= conv_min_tokens) park_live_slot(slot);
            if (!best->mtp_ok) mtp_live = false;
            have_prev = true;
            ncx_ckpt_restore(e, *best);
            reused = (int)best->toks.size();
            const_cast<NcxCkpt*>(best)->used = ++clock;
            live.resize((size_t)reused);
            live_imgs = new_live_imgs;
            prune();
            std::printf("RESUME %d\n", reused);
        } else {
            park_live_slot(slot);
            e.reset_slot(slot);
            if (e.mtp.loaded) e.mtp.reset_ring(0);
            live.clear();
            live_imgs = new_live_imgs;
            live_prompt_len = 0;
            cks.clear();
        }
        e.slots[(size_t)slot].mtp_live = mtp_live;
        live.insert(live.end(), ids.begin() + reused, ids.end());
        if (mtp_live) {
            if (!is_bgen && !any_active()) {
                e.mtp_begin_request(ids.data(), (int)ids.size());
            } else {
                const int n_tail = std::min((int)ids.size(), 256);
                e.mtp_note_tokens(ids.data() + ((int)ids.size() - n_tail), n_tail);
            }
        }
        // ---- prefill (with chunked-prefill interleaving + BYIELD short-prompt preemption) ----
        const int n = (int)ids.size();
        live_prompt_len = n;
        int o = reused;
        bool stopped = false, yielded = false;
        int yslot = slot;
        double last_pp = t0;
        // If the prompt ends with trailing [THINK] (34) / [/THINK] (35) tokens (e.g. reasoning_effort=none),
        // split right before them so we save a checkpoint at [/INST]: multi-turn follow-ups omit the empty
        // thinking block on historical turns and would otherwise miss the end-of-prompt checkpoint by 1-2 tokens.
        int pre_tail = -1;
        if (prefix_cache && !has_new_img_tokens && n >= 18) {
            int pt = n;
            if (pt > 0 && ids[(size_t)(pt - 1)] == 35) --pt;
            if (pt > 0 && ids[(size_t)(pt - 1)] == 34) --pt;
            if (pt < n && pt > reused && pt >= 16) pre_tail = pt;
        }
        static const int interleave_chunk = std::getenv("NCX_INTERLEAVE_CHUNK") ? std::max(64, std::atoi(std::getenv("NCX_INTERLEAVE_CHUNK"))) : 1024;
        static const int interleave_steps = std::getenv("NCX_INTERLEAVE_STEPS") ? std::max(0, std::atoi(std::getenv("NCX_INTERLEAVE_STEPS"))) : 4;
        const int pp_main_end = (pre_tail > 0 ? pre_tail : n);
        const int ppc = (has_new_img_tokens || (is_bgen && any_active())) ? tmax : e.pp_begin(pp_main_end - o, tmax);
        while (o < n) {
            const int chunk_cap = (is_bgen && interleave_steps > 0 && any_active()) ? std::min(ppc, interleave_chunk) : ppc;
            int T = std::min(chunk_cap, n - o);
            if (pre_tail > o && o + T > pre_tail) T = pre_tail - o;
            const int to4k = 4096 - (o % 4096);
            if (to4k < T) T = to4k;
            if (ppc > tmax && T <= 8 && o + T < n && o + T != pre_tail) T = std::min(n - o, 9);
            e.forward(ids.data() + o, T);
            if (mtp_live) {
                const bool img_save = e.img_active;
                e.img_active = false;
                mtp_prefill_chunk(e, ids.data(), o, T, n, have_prev);
                e.img_active = img_save;
            }
            o += T;
            if (o == n) e.logits(T - 1, 1);
            if (o < n && (o % 4096 == 0 || o == pre_tail)) { std::vector<int> save(live); live.resize((size_t)o); add_ckpt(); live = std::move(save); }
            const double nw = now_s();
            if (nw - last_pp > 0.25 || o == n) {
                std::printf("PP %d %d %.2f %.2f\n", o, n, (nw - t0) * 1000.0, (o - reused) / std::max(1e-9, nw - t0));
                std::fflush(stdout);
                last_pp = nw;
            }
            if (stop_req()) { stopped = true; break; }
            if (o < n && !has_new_img_tokens && yield_req()) {
                const int req_s = q.byield_slot.load();
                if (req_s >= 0 && req_s < nslots && !act[(size_t)req_s].active && (is_bgen ? (req_s == slot) : true)) {
                    live.resize((size_t)o);
                    add_ckpt();
                    yslot = req_s;
                    if (yslot != slot && !cks.empty()) {
                        const NcxCkpt yck = cks.back();
                        bool dummy_mtp = false;
                        ncx_clone_slot_prefix(e, slot, yslot, yck, dummy_mtp);
                        slot_live[(size_t)yslot] = yck.toks;
                        slot_live_imgs[(size_t)yslot] = yck.imgs;
                        slot_cks[(size_t)yslot].clear();
                        slot_cks[(size_t)yslot].push_back(yck);
                    }
                    yielded = true;
                    break;
                }
            }
            if (is_bgen && o < n && interleave_steps > 0 && any_active()) {
                const bool img_save = e.img_active;
                e.img_active = false;
                for (int is = 0; is < interleave_steps && any_active() && !stop_req() && !yield_req(); ++is) step_active_slots();
                e.bind_slot(slot);
                if (e.mtp.loaded) e.bind_mtp_slot(slot);
                e.img_active = img_save;
            }
        }
        e.img_active = false;
        const double pp_ms = (now_s() - t0) * 1000.0;
        if (yielded) {
            std::printf("YIELDED %d %d\n", yslot, o);
            std::printf("DONE 0 %d %.2f 0.00 yield 0 0 %d 0 0\n", n, pp_ms, reused);
            if (is_bgen) std::printf("BADM %d 0\n", slot);
            std::fflush(stdout);
            continue;
        }
        if (stopped) {
            if (e.pp_on) e.pp_end();
            live.resize((size_t)o);
            prune();
            std::printf("DONE 0 %d %.2f 0.00 stopped 0 0 %d 0 0\n", n, pp_ms, reused);
            if (is_bgen) std::printf("BADM %d 0\n", slot);
            std::fflush(stdout);
            continue;
        }
        add_ckpt();  // end of prompt
        if (max_new == 0) {
            if (e.pp_on) e.pp_end();
            std::printf("DONE 0 %d %.2f 0.00 length 0 0 %d %llu %llu\n", n, pp_ms, reused, (unsigned long long)(e.tier.hits - h0),
                        (unsigned long long)(e.tier.hits - h0 + e.tier.misses - m0));
            if (is_bgen) std::printf("BADM %d 0\n", slot);
            std::fflush(stdout);
            continue;
        }
        // ---- decode ----
        if (!std::isfinite(temp) || temp < 0.f) temp = 0.f;
        auto pick = [&]() -> int {
            if (temp <= 0.f) return e.argmax_row0();
            return ncx_sample_gpu(e, row, temp, top_p, min_p, top_k, rng);
        };
        int next = pick();
        if (is_bgen) {
            std::printf("T %d\n", next);
            const bool is_eos = (next == 2);
            const bool is_stop = stop_req() || q.bstop[slot].load();
            const bool is_done = is_eos || is_stop || max_new <= 1 || (e.pos + 1 >= e.max_ctx);
            const char* fin = is_eos ? "stop" : is_stop ? "stopped" : "length";
            std::printf("DONE 1 %d %.2f 0.00 %s 0 0 %d %llu %llu 0 0\n", n, pp_ms, fin, reused, (unsigned long long)(e.tier.hits - h0),
                        (unsigned long long)(e.tier.hits - h0 + e.tier.misses - m0));
            if (is_done) {
                q.bstop[slot].store(false);
                std::printf("BADM %d 0\n", slot);
            } else {
                auto& as = act[(size_t)slot];
                as.active = true;
                as.max_new = max_new;
                as.gen_cnt = 1;
                as.next_tok = next;
                as.temp = temp;
                as.top_p = top_p;
                as.min_p = min_p;
                as.top_k = top_k;
                as.rng = rng;
                as.tg0 = now_s();
                as.drafted = 0;
                as.accepted = 0;
                if (mtp_live) e.mtp_note_tokens(&next, 1);
                std::printf("BADM %d 1\n", slot);
            }
            std::fflush(stdout);
            continue;
        }
        int gen_cnt = 0;
        const char* finish = "length";
        const double tg0 = now_s();
        unsigned long long pred_drafted = 0, pred_accepted = 0, look_drafted = 0, look_accepted = 0;
        unsigned long long mtp_drafted = 0, mtp_accepted = 0, mtp_used = 0, mtp_cycles = 0, mtp_emitted = 0;
        // Speculative decode: greedy by default; opt-in sampled mode (NCX_SPEC_SAMPLED=1) via lossless Target Direct Sample Match.
        // Lossless: each verified row calls the exact same target sampler/RNG as plain decode and stops at the first mismatch.
        static const bool spec_sampled_on = std::getenv("NCX_SPEC_SAMPLED") && std::atoi(std::getenv("NCX_SPEC_SAMPLED")) != 0;
        if (g_serve_spec && (temp <= 0.f || spec_sampled_on)) {
            static Spec2* sp_greedy = nullptr;   // keep greedy and sampled cost/acceptance calibration separate
            static Spec2* sp_sampled = nullptr;
            static float last_sampled_temp = -1.f;
            Spec2*& sp_slot = (temp <= 0.f) ? sp_greedy : sp_sampled;
            if (!sp_slot) sp_slot = new Spec2(e);
            Spec2& S = *sp_slot;
            if (temp > 0.f) {
                if (last_sampled_temp > 0.f && std::fabs(temp - last_sampled_temp) > 0.15f) {
                    S.mtp_rate_ratio = 1.0;
                    S.since_mtp = 0;
                }
                last_sampled_temp = temp;
            }
            const size_t local_exp = e.pack.experts.size() > (size_t)e.peer_expert_count ? (e.pack.experts.size() - (size_t)e.peer_expert_count) : 1;
            const bool peer_shrunk = e.peer_pool && (size_t)e.tier.nhot_active * 4 < local_exp;
            S.cfg.use_mtp = mtp_live && e.acfg.spec_mtp && !peer_shrunk;  // the MTP cells are filled during prefill and checkpointed (sp-draft)
            S.cfg.rho0 = e.acfg.spec_rho0;
            S.cfg.max_t = e.acfg.spec_max_t;
            std::vector<int> pred;
            {
                const char* p = predcsv.c_str();
                char* endp = nullptr;
                while (*p) {
                    long v = std::strtol(p, &endp, 10);
                    if (endp == p) break;
                    if (v < 0 || v >= VOCAB) { pred.clear(); break; }
                    pred.push_back((int)v);
                    p = endp;
                    if (*p == ',') ++p;
                }
            }
            S.set_prediction(pred);
            S.begin(ids, next);
            if (mtp_live) e.mtp_note_tokens(&next, 1);
            const bool cpu_prev = e.cpu_experts_on;
            e.cpu_experts_on = e.spec_allow_cpu_experts();
            std::vector<int> emitted;
            int y = next;
            std::printf("T %d\n", y);
            std::fflush(stdout);
            ++gen_cnt;
            if (y == 2) finish = "stop";
            std::function<int(int)> row_sampler;
            if (temp > 0.f) {
                row_sampler = [&](int r) -> int {
                    return ncx_sample_gpu_ptr(e, e.d_logits + (size_t)r * VOCAB, row, temp, top_p, min_p, top_k, rng);
                };
            }
            while (std::strcmp(finish, "length") == 0 && gen_cnt < max_new && e.pos + 2 < e.max_ctx) {
                if (stop_req()) { finish = "stopped"; break; }
                S.cfg.max_t = std::max(1, std::min(e.acfg.spec_max_t, e.max_ctx - e.pos - 1));
                bool stop = false;
                const int n = spec2_cycle(S, y, max_new - gen_cnt, emitted, stop, row_sampler);
                live.push_back(y);  // y was fed
                for (int i = 0; i + 1 < n; ++i) live.push_back(emitted[(size_t)i]);  // so were the accepted drafts; the last emitted token is not fed yet
                for (int i = 0; i < n; ++i) { std::printf("T %d\n", emitted[(size_t)i]); ++gen_cnt; }
                std::fflush(stdout);
                if (n <= 0) break;
                y = emitted.back();
                if (stop || y == 2) { finish = (y == 2) ? "stop" : "length"; break; }
            }
            e.cpu_experts_on = cpu_prev;
            if (e.mtp.anchor_ready) { --e.mtp.mpos; e.mtp.anchor_ready = false; }
            if (std::getenv("NCX_SPEC_DEBUG")) std::fprintf(stderr, "[ncx] spec end: live %zu pos %d gen %d finish %s mpos %d\n", live.size(), e.pos, gen_cnt, finish, e.mtp.mpos);
            pred_drafted = S.st.drafted[0]; pred_accepted = S.st.accepted[0];
            look_drafted = S.st.drafted[1]; look_accepted = S.st.accepted[1];
            mtp_drafted = S.st.drafted[2]; mtp_accepted = S.st.accepted[2];
            mtp_used = S.st.used[2];
            mtp_cycles = S.st.plain + S.st.used[0] + S.st.used[1] + S.st.used[2];
            mtp_emitted = S.st.emitted;
            next = -1;
            if (gen_cnt >= max_new && std::strcmp(finish, "stop") != 0 && std::strcmp(finish, "stopped") != 0) finish = "length";
        }
        while (next >= 0 && gen_cnt < max_new) {
            if (stop_req()) { finish = "stopped"; break; }
            std::printf("T %d\n", next);
            std::fflush(stdout);
            ++gen_cnt;
            if (next == 2) { finish = "stop"; break; }
            if (gen_cnt >= max_new || e.pos + 1 >= e.max_ctx) { finish = "length"; break; }
            e.forward(&next, 1);
            live.push_back(next);
            e.logits(0, 1);
            next = pick();
        }
        const double tg_ms = (now_s() - tg0) * 1000.0;
        add_ckpt();  // end of generation (covers the prompt and every token fed back)
        std::printf("DONE %d %d %.2f %.2f %s %llu %llu %d %llu %llu %llu %llu\n", gen_cnt, n, pp_ms, tg_ms, finish, mtp_accepted, mtp_drafted, reused,
                    (unsigned long long)(e.tier.hits - h0), (unsigned long long)(e.tier.hits - h0 + e.tier.misses - m0), pred_drafted, pred_accepted);
        if (mtp_drafted || mtp_used)
            std::fprintf(stderr, "[ncx] MTP_STATS used=%llu accepted=%llu drafted=%llu cycles=%llu emitted=%llu\n",
                         mtp_used, mtp_accepted, mtp_drafted, mtp_cycles, mtp_emitted);
        if (look_drafted || pred_drafted)
            std::fprintf(stderr, "[ncx] spec: pred %llu/%llu accepted, lookup %llu/%llu accepted, %d tokens in %.0f ms\n", pred_accepted, pred_drafted, look_accepted, look_drafted,
                         gen_cnt, tg_ms);
        std::fflush(stdout);
    }
    rd.detach();
    return 0;
}
