#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <spirv-tools/libspirv.h>
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#define EXPORT __attribute__((visibility("default")))

#define OP_EXT_INST_IMPORT 11
#define OP_EXT_INST 12
#define OP_ENTRY_POINT 15
#define OP_TYPE_VECTOR 23
#define OP_TYPE_IMAGE 25
#define OP_TYPE_SAMPLED_IMAGE 27
#define OP_TYPE_ARRAY 28
#define OP_TYPE_STRUCT 30
#define OP_TYPE_POINTER 32
#define OP_CONSTANT 43
#define OP_LABEL 248
#define OP_FUNCTION 54
#define OP_FUNCTION_PARAMETER 55
#define OP_FUNCTION_END 56
#define OP_FUNCTION_CALL 57
#define OP_VARIABLE 59
#define OP_DECORATE 71
#define OP_ACCESS_CHAIN 65
#define OP_IN_BOUNDS_ACCESS_CHAIN 66
#define OP_COMPOSITE_CONSTRUCT 80
#define OP_IMAGE_QUERY_SIZE_LOD 103
#define OP_IMAGE_QUERY_SIZE 104
#define OP_COMPOSITE_EXTRACT 81
#define OP_F_ADD 129
#define OP_F_SUB 131
#define OP_VECTOR_TIMES_SCALAR 142
#define GLSL_FMIX 46

#define SC_UNIFORM_CONSTANT 0
#define DECORATION_BINDING 33
#define DECORATION_DESCRIPTOR_SET 34
#define FC_INLINE 0x1
#define FC_DONT_INLINE 0x2

#define K_PARAM 1
#define K_FROM_PARAM 2
#define K_CONSTRUCT 4
#define K_STRUCT_TYPE 8

static PFN_vkGetInstanceProcAddr next_gipa;
static PFN_vkGetDeviceProcAddr next_gdpa;
static VkInstance g_instance;
static VkDevice g_device;
static uint32_t g_max_sampled_images = 16;

static int debug(void) { return getenv("VIV_SPV_INLINE_DEBUG") != NULL; }
static int enabled(const char *off_var) { return getenv(off_var) == NULL; }

struct func {
    uint32_t id;
    size_t control_at;
    int needed;
    int entry;
};

struct call {
    int caller;
    uint32_t callee;
};

struct plan {
    uint32_t *code;
    int inline_needed;
    int simplify_needed;
    int strip_needed;
    int mix_needed;
    int chain_needed;
};

static int func_index(struct func *f, int n, uint32_t id) {
    for (int i = 0; i < n; i++)
        if (f[i].id == id) return i;
    return -1;
}

static uint32_t image_count(const uint32_t *code, size_t words, uint32_t bound) {
    uint32_t *weight = calloc(bound, sizeof *weight);
    uint32_t *constant = calloc(bound, sizeof *constant);
    uint32_t *pointee = calloc(bound, sizeof *pointee);
    uint32_t total = 0;
    if (!weight || !constant || !pointee) goto out;
    for (size_t i = 5; i < words;) {
        uint32_t op = code[i] & 0xffff, len = code[i] >> 16;
        if (len == 0 || i + len > words) break;
        const uint32_t *w = &code[i];
        if (op == OP_TYPE_IMAGE && len > 7 && w[1] < bound && w[7] == 1) weight[w[1]] = 1;
        else if (op == OP_TYPE_SAMPLED_IMAGE && len > 2 && w[1] < bound) weight[w[1]] = 1;
        else if (op == OP_CONSTANT && len > 3 && w[2] < bound) constant[w[2]] = w[3];
        else if (op == OP_TYPE_ARRAY && len > 3 && w[1] < bound && w[2] < bound && w[3] < bound)
            weight[w[1]] = weight[w[2]] * constant[w[3]];
        else if (op == OP_TYPE_POINTER && len > 3 && w[1] < bound && w[3] < bound && w[2] == SC_UNIFORM_CONSTANT)
            pointee[w[1]] = w[3];
        else if (op == OP_VARIABLE && len > 3 && w[1] < bound && w[3] == SC_UNIFORM_CONSTANT && pointee[w[1]] < bound)
            total += weight[pointee[w[1]]];
        i += len;
    }
out:
    free(weight);
    free(constant);
    free(pointee);
    return total;
}

static int has_type_and_id(uint32_t op) {
    if (op >= 109 && op <= 148) return 1;
    switch (op) {
    case 1: case OP_EXT_INST: case 41: case 42: case OP_CONSTANT: case 44: case 45:
    case OP_FUNCTION_PARAMETER: case OP_VARIABLE: case 61: case 65: case 66: case 79:
    case OP_COMPOSITE_CONSTRUCT: case OP_COMPOSITE_EXTRACT: case 82: case 83: case 169: case 245:
        return 1;
    }
    return 0;
}

static uint32_t *premix(const uint32_t *code, size_t *words_io, int *count) {
    size_t words = *words_io;
    *count = 0;
    if (words < 5) return NULL;
    uint32_t bound = code[3], glsl = 0, *out = NULL;
    uint32_t *rtype = calloc(bound, sizeof *rtype), *vcomp = calloc(bound, sizeof *vcomp);
    size_t *def_at = calloc(bound, sizeof *def_at), *at = calloc(words / 8 + 1, sizeof *at);
    uint8_t *isvec = calloc(bound, 1);
    int n = 0;
    if (!rtype || !vcomp || !def_at || !at || !isvec) goto out;
    for (size_t i = 5; i < words;) {
        uint32_t op = code[i] & 0xffff, len = code[i] >> 16;
        if (len == 0 || i + len > words) goto out;
        const uint32_t *w = &code[i];
        if (op == OP_EXT_INST_IMPORT && len > 5 && w[1] < bound && !memcmp(&w[2], "GLSL.std.450", 13)) glsl = w[1];
        else if (op == OP_TYPE_VECTOR && len > 3 && w[1] < bound) { isvec[w[1]] = 1; vcomp[w[1]] = w[2]; }
        else if (has_type_and_id(op) && len > 2 && w[2] < bound) { rtype[w[2]] = w[1]; def_at[w[2]] = i; }
        i += len;
    }
    if (!glsl) goto out;
    for (size_t i = 5; i < words;) {
        uint32_t op = code[i] & 0xffff, len = code[i] >> 16;
        const uint32_t *w = &code[i];
        if (op == OP_EXT_INST && len == 8 && w[3] == glsl && w[4] == GLSL_FMIX && w[1] < bound && isvec[w[1]] &&
            w[7] < bound && def_at[w[7]]) {
            const uint32_t *c = &code[def_at[w[7]]];
            uint32_t cop = c[0] & 0xffff, clen = c[0] >> 16;
            if (cop == OP_COMPOSITE_CONSTRUCT && clen >= 4 && c[1] == w[1] && c[3] < bound && rtype[c[3]] == vcomp[w[1]]) {
                int splat = 1;
                for (uint32_t k = 4; k < clen; k++) if (c[k] != c[3]) splat = 0;
                if (splat) at[n++] = i;
            }
        }
        i += len;
    }
    if (!n) goto out;
    out = malloc((words + 7 * n) * 4);
    if (!out) goto out;
    memcpy(out, code, 5 * 4);
    out[3] = bound + 2 * n;
    size_t o = 5;
    int k = 0;
    uint32_t next = bound;
    for (size_t i = 5; i < words;) {
        uint32_t len = code[i] >> 16;
        const uint32_t *w = &code[i];
        if (k < n && at[k] == i) {
            uint32_t T = w[1], Y = w[2], a = w[5], b = w[6], s = code[def_at[w[7]] + 3], t1 = next++, t2 = next++;
            uint32_t ins[15] = { (5u << 16) | OP_F_SUB, T, t1, b, a,
                                 (5u << 16) | OP_VECTOR_TIMES_SCALAR, T, t2, t1, s,
                                 (5u << 16) | OP_F_ADD, T, Y, a, t2 };
            memcpy(&out[o], ins, sizeof ins);
            o += 15;
            k++;
        } else {
            memcpy(&out[o], w, len * 4);
            o += len;
        }
        i += len;
    }
    *words_io = o;
    *count = n;
out:
    free(rtype); free(vcomp); free(def_at); free(at); free(isvec);
    return out;
}

static int analyze(const uint32_t *code, size_t words, struct plan *p) {
    memset(p, 0, sizeof *p);
    if (words < 5) return 0;
    uint32_t bound = code[3];
    uint8_t *kind = calloc(bound, 1), *isconst = calloc(bound, 1), *chain = calloc(bound, 1), *isptr = calloc(bound, 1);
    struct func *f = calloc(words / 4 + 1, sizeof *f);
    struct call *c = calloc(words / 4 + 1, sizeof *c);
    uint32_t *entries = calloc(words / 4 + 1, sizeof *entries);
    int nf = 0, nc = 0, ne = 0, cur = -1, ok = 0;
    if (!kind || !isconst || !chain || !isptr || !f || !c || !entries) goto out;

    for (size_t i = 5; i < words;) {
        uint32_t op = code[i] & 0xffff, len = code[i] >> 16;
        if (len == 0 || i + len > words) goto out;
        const uint32_t *w = &code[i];
        if (op == OP_ENTRY_POINT && len > 3) { /* at least one word of name, which `entries` is sized for */
            entries[ne++] = w[2];
        } else if (op == OP_FUNCTION && len > 3) {
            f[nf].id = w[2];
            f[nf].control_at = i + 3;
            cur = nf++;
        } else if (op == OP_FUNCTION_END) {
            cur = -1;
        } else if (op == OP_TYPE_POINTER && len > 1 && w[1] < bound) {
            isptr[w[1]] = 1;
        } else if (op == OP_TYPE_STRUCT && len > 1 && w[1] < bound) {
            kind[w[1]] |= K_STRUCT_TYPE;
        } else if (op == OP_FUNCTION_PARAMETER && len > 2 && w[2] < bound) {
            kind[w[2]] |= K_PARAM;
            if (cur >= 0 && !(w[1] < bound && isptr[w[1]])) f[cur].needed = 1;
        } else if (op == OP_COMPOSITE_EXTRACT && len > 3 && w[2] < bound && w[3] < bound) {
            if (kind[w[3]] & (K_PARAM | K_FROM_PARAM)) kind[w[2]] |= K_FROM_PARAM;
            if (kind[w[3]] & K_CONSTRUCT) p->simplify_needed = 1;
        } else if (op == OP_COMPOSITE_CONSTRUCT && len > 2 && w[2] < bound) {
            if (w[1] < bound && (kind[w[1]] & K_STRUCT_TYPE)) kind[w[2]] |= K_CONSTRUCT;
            for (uint32_t k = 3; k < len; k++)
                if (w[k] < bound && (kind[w[k]] & (K_PARAM | K_FROM_PARAM)) && cur >= 0) f[cur].needed = 1;
        } else if (((op >= 41 && op <= 46) || (op >= 48 && op <= 52)) && len > 2 && w[2] < bound) {
            isconst[w[2]] = 1;
        } else if ((op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN) && len > 3 && w[2] < bound && w[3] < bound) {
            uint8_t dyn = chain[w[3]] & 2;
            for (uint32_t k = 4; k < len; k++)
                if (w[k] >= bound || !isconst[w[k]]) dyn = 2;
            if ((chain[w[3]] & 1) && dyn) p->chain_needed = 1;
            chain[w[2]] = 1 | dyn;
        } else if (op == OP_FUNCTION_CALL && len > 3 && cur >= 0) {
            c[nc].caller = cur;
            c[nc].callee = w[3];
            nc++;
        }
        i += len;
    }

    for (int i = 0; i < ne; i++) {
        int k = func_index(f, nf, entries[i]);
        if (k >= 0) f[k].entry = 1;
    }
    for (int changed = 1; changed;) {
        changed = 0;
        for (int i = 0; i < nc; i++) {
            int callee = func_index(f, nf, c[i].callee);
            int caller = c[i].caller;
            if (callee >= 0 && f[callee].needed && !f[caller].entry && !f[caller].needed) {
                f[caller].needed = 1;
                changed = 1;
            }
        }
    }
    for (int i = 0; i < nc; i++) {
        int callee = func_index(f, nf, c[i].callee);
        if (callee >= 0 && f[callee].needed) p->inline_needed = 1;
    }

    if (enabled("VIV_SPV_NO_STRIP") && image_count(code, words, bound) > g_max_sampled_images)
        p->strip_needed = 1;
    if (!enabled("VIV_SPV_NO_SIMPLIFY")) p->simplify_needed = 0;
    if (!enabled("VIV_SPV_NO_COMBINE")) p->chain_needed = 0;
    if (p->inline_needed && enabled("VIV_SPV_NO_SIMPLIFY")) p->simplify_needed = 1;

    if (p->inline_needed) {
        p->code = malloc(words * 4);
        if (!p->code) goto out;
        memcpy(p->code, code, words * 4);
        for (int i = 0; i < nf; i++) {
            uint32_t *ctl = &p->code[f[i].control_at];
            if (f[i].needed) *ctl &= ~FC_DONT_INLINE;
            else *ctl = (*ctl & ~FC_INLINE) | FC_DONT_INLINE;
        }
    }
    ok = 1;
out:
    free(kind);
    free(isconst);
    free(chain);
    free(isptr);
    free(f);
    free(c);
    free(entries);
    return ok;
}

static spv_binary rewrite(const uint32_t *code, size_t words, const struct plan *p) {
    const char *flags[16];
    size_t n = 0;
    if (p->inline_needed) {
        flags[n++] = "--eliminate-dead-branches";
        flags[n++] = "--eliminate-dead-code-aggressive";
        flags[n++] = "--merge-return";
        flags[n++] = "--inline-entry-points-exhaustive";
        flags[n++] = "--eliminate-dead-functions";
    }
    if (p->mix_needed && !p->inline_needed) flags[n++] = "--eliminate-dead-code-aggressive";
    if (p->chain_needed) flags[n++] = "--combine-access-chains";
    if (p->simplify_needed) flags[n++] = "--simplify-instructions";
    if (p->strip_needed) {
        flags[n++] = "--remove-unused-interface-variables";
        flags[n++] = "--eliminate-dead-variables";
    }
    spv_binary out = NULL;
    spv_optimizer_t *opt = spvOptimizerCreate(SPV_ENV_VULKAN_1_3);
    spv_optimizer_options o = spvOptimizerOptionsCreate();
    spvOptimizerOptionsSetRunValidator(o, false);
    if (!spvOptimizerRegisterPassesFromFlags(opt, flags, n) ||
        spvOptimizerRun(opt, p->code ? p->code : code, words, &out, o) != SPV_SUCCESS)
        out = NULL;
    spvOptimizerOptionsDestroy(o);
    spvOptimizerDestroy(opt);
    return out;
}

#define OP_NAME 5
#define OP_TYPE_INT 21
#define OP_LOAD 61

struct extract {
    size_t at;
    uint32_t load, member_load;
};

static uint32_t find_or_add(const uint32_t *code, size_t end, uint32_t *decl, size_t *nd, uint32_t *next,
                            uint32_t op, uint32_t a, uint32_t b, int id_at) {
    uint32_t len = 4;
    for (int pass = 0; pass < 2; pass++) {
        const uint32_t *c = pass ? decl : code;
        for (size_t i = pass ? 0 : 5, e = pass ? *nd : end; i < e; i += c[i] >> 16) {
            const uint32_t *w = &c[i];
            if ((w[0] >> 16) == 0) break;
            if (w[0] == ((len << 16) | op) && w[id_at == 1 ? 2 : 1] == a && w[3] == b) return w[id_at];
        }
    }
    uint32_t id = (*next)++, *w = &decl[*nd];
    w[0] = (len << 16) | op;
    w[id_at] = id;
    w[id_at == 1 ? 2 : 1] = a;
    w[3] = b;
    *nd += len;
    return id;
}

static uint32_t *unload(const uint32_t *code, size_t *words_io, int *count) {
    size_t words = *words_io, first_fn = 0, ne = 0, nd = 0, o = 0;
    *count = 0;
    if (words < 5) return NULL;
    uint32_t bound = code[3], next = bound, *out = NULL;
    uint32_t *rtype = calloc(bound, sizeof *rtype), *uses = calloc(bound, sizeof *uses), *nex = calloc(bound, sizeof *nex);
    size_t *tdef = calloc(bound, sizeof *tdef), *ldef = calloc(bound, sizeof *ldef);
    struct extract *ex = calloc(words / 5 + 1, sizeof *ex);
    uint32_t *decl = NULL;
    if (!rtype || !uses || !nex || !tdef || !ldef || !ex) goto out;
    for (size_t i = 5; i < words;) {
        uint32_t op = code[i] & 0xffff, len = code[i] >> 16;
        if (len == 0 || i + len > words) goto out;
        const uint32_t *w = &code[i];
        if (op == OP_FUNCTION && !first_fn) first_fn = i;
        if ((op == OP_TYPE_STRUCT || op == OP_TYPE_POINTER) && len > 1 && w[1] < bound) tdef[w[1]] = i;
        else if (has_type_and_id(op) && len > 2 && w[2] < bound) rtype[w[2]] = w[1];
        if (first_fn) {
            for (uint32_t k = 1; k < len; k++) if (w[k] < bound) uses[w[k]]++;
            if (op == OP_LOAD && len == 4 && w[1] < bound && w[2] < bound && tdef[w[1]] && (code[tdef[w[1]]] & 0xffff) == OP_TYPE_STRUCT)
                ldef[w[2]] = i;
            else if (op == OP_COMPOSITE_EXTRACT && len > 4 && w[3] < bound && ldef[w[3]]) {
                nex[w[3]]++;
                ex[ne].at = i;
                ex[ne++].load = w[3];
            }
        }
        i += len;
    }
    for (uint32_t id = 0; id < bound; id++)
        if (ldef[id] && (!nex[id] || uses[id] != nex[id] + 1)) ldef[id] = 0;
    size_t kept = 0;
    for (size_t k = 0; k < ne; k++) {
        if (!ldef[ex[k].load]) continue;
        const uint32_t *l = &code[ldef[ex[k].load]], *e = &code[ex[k].at];
        uint32_t L = ex[k].load, pt = l[3] < bound ? rtype[l[3]] : 0;
        const uint32_t *st = &code[tdef[l[1]]];
        if (uses[L] != nex[L] + 1 || !pt || pt >= bound || !tdef[pt] || (code[tdef[pt]] & 0xffff) != OP_TYPE_POINTER ||
            e[4] + 2 >= (st[0] >> 16)) {
            ldef[L] = 0;
            continue;
        }
        ex[kept++] = ex[k];
    }
    for (size_t k = 0; k < kept; k++) if (!ldef[ex[k].load]) ex[k--] = ex[--kept];
    ne = kept;
    if (!ne || !first_fn) goto out;
    decl = malloc((12 * ne + 4) * 4);
    out = malloc((words + 21 * ne + 4) * 4);
    if (!decl || !out) { free(out); out = NULL; goto out; }

    uint32_t uint_t = 0;
    for (size_t i = 5; i < first_fn; i += code[i] >> 16)
        if (code[i] == ((4u << 16) | OP_TYPE_INT) && code[i + 2] == 32 && code[i + 3] == 0) uint_t = code[i + 1];
    if (!uint_t) {
        uint_t = next++;
        decl[nd++] = (4u << 16) | OP_TYPE_INT; decl[nd++] = uint_t; decl[nd++] = 32; decl[nd++] = 0;
    }
    uint32_t *body = malloc((words - first_fn + 9 * ne) * 4);
    if (!body) { free(out); out = NULL; goto out; }
    size_t b = 0;
    for (size_t i = first_fn; i < words;) {
        uint32_t op = code[i] & 0xffff, len = code[i] >> 16;
        const uint32_t *w = &code[i];
        if (op == OP_LOAD && len == 4 && w[2] < bound && ldef[w[2]] == i) {
            uint32_t sc = code[tdef[rtype[w[3]]] + 2];
            const uint32_t *st = &code[tdef[w[1]]];
            for (size_t k = 0; k < ne; k++) {
                if (ex[k].load != w[2]) continue;
                const uint32_t *e = &code[ex[k].at];
                uint32_t mt = st[2 + e[4]], rest = (e[0] >> 16) > 5;
                uint32_t ptr_t = find_or_add(code, first_fn, decl, &nd, &next, OP_TYPE_POINTER, sc, mt, 1);
                uint32_t idx = find_or_add(code, first_fn, decl, &nd, &next, OP_CONSTANT, uint_t, e[4], 2);
                uint32_t chain = next++, val = rest ? next++ : e[2];
                uint32_t ins[9] = { (5u << 16) | OP_ACCESS_CHAIN, ptr_t, chain, w[3], idx,
                                    (4u << 16) | OP_LOAD, mt, val, chain };
                memcpy(&body[b], ins, sizeof ins);
                b += 9;
                ex[k].member_load = rest ? val : 0;
            }
        } else if (op == OP_COMPOSITE_EXTRACT && len > 4 && w[3] < bound && ldef[w[3]]) {
            for (size_t k = 0; k < ne; k++) {
                if (ex[k].at != i || !ex[k].member_load) continue;
                body[b++] = ((len - 1) << 16) | OP_COMPOSITE_EXTRACT;
                body[b++] = w[1]; body[b++] = w[2]; body[b++] = ex[k].member_load;
                memcpy(&body[b], &w[5], (len - 5) * 4);
                b += len - 5;
            }
        } else {
            memcpy(&body[b], w, len * 4);
            b += len;
        }
        i += len;
    }
    memcpy(out, code, 5 * 4);
    out[3] = next;
    o = 5;
    for (size_t i = 5; i < first_fn;) {
        uint32_t op = code[i] & 0xffff, len = code[i] >> 16;
        if (!((op == OP_NAME || op == OP_DECORATE) && code[i + 1] < bound && ldef[code[i + 1]])) {
            memcpy(&out[o], &code[i], len * 4);
            o += len;
        }
        i += len;
    }
    memcpy(&out[o], decl, nd * 4); o += nd;
    memcpy(&out[o], body, b * 4); o += b;
    free(body);
    *words_io = o;
    *count = (int)ne;
out:
    free(rtype); free(uses); free(nex); free(tdef); free(ldef); free(ex); free(decl);
    return out;
}

struct binding_ref {
    uint32_t set;
    uint32_t binding;
};

struct module_info {
    VkShaderModule module;
    struct binding_ref *bindings;
    uint32_t n;
    uint32_t *early_code;
    size_t early_words;
    VkShaderModule early;
    int size_query;
};

struct set_info {
    VkDescriptorSetLayout layout;
    VkDescriptorSetLayoutCreateFlags flags;
    VkDescriptorSetLayoutBinding *bindings;
    VkSampler *samplers;
    uint32_t n;
};

struct pipeline_layout_info {
    VkPipelineLayout layout;
    VkPipelineLayoutCreateFlags flags;
    VkDescriptorSetLayout *sets;
    uint32_t n_sets;
    VkPushConstantRange *push;
    uint32_t n_push;
};

static pthread_mutex_t layouts_lock = PTHREAD_MUTEX_INITIALIZER;
static struct module_info *modules;
static size_t n_modules, cap_modules;
static struct set_info *sets;
static size_t n_sets, cap_sets;
static struct pipeline_layout_info *pipeline_layouts;
static size_t n_pipeline_layouts, cap_pipeline_layouts;

#define PUSH(arr, n, cap, item) do { \
    if (n == cap) { \
        size_t new_cap = cap ? cap * 2 : 64; \
        void *grown = realloc(arr, new_cap * sizeof *arr); \
        if (grown) { arr = grown; cap = new_cap; } \
    } \
    if (n < cap) arr[n++] = item; \
} while (0)

static void push_set(struct set_info s) { PUSH(sets, n_sets, cap_sets, s); }
static void push_pipeline_layout(struct pipeline_layout_info p) { PUSH(pipeline_layouts, n_pipeline_layouts, cap_pipeline_layouts, p); }

#define OP_EXECUTION_MODE 16
#define OP_MEMBER_DECORATE 72
#define OP_IMAGE_WRITE 99
#define OP_ATOMIC_LOAD 227
#define OP_ATOMIC_XOR 242
#define OP_KILL 252
#define OP_TERMINATE_INVOCATION 4416
#define OP_DEMOTE_TO_HELPER_INVOCATION 5380
#define MODEL_FRAGMENT 4
#define MODE_EARLY_FRAGMENT_TESTS 9
#define MODE_DEPTH_REPLACING 12
#define MODE_STENCIL_REF_REPLACING 5027
#define DECORATION_BUFFER_BLOCK 3
#define DECORATION_BUILTIN 11
#define BUILTIN_SAMPLE_MASK 20
#define BUILTIN_FRAG_DEPTH 22
#define BUILTIN_FRAG_STENCIL_REF 5014
#define SC_STORAGE_BUFFER 12

static uint32_t *early_tests(const uint32_t *code, size_t words, size_t *out_words) {
    size_t last_entry = 0, n_frag = 0;
    for (size_t i = 5; i < words;) {
        const uint32_t *w = code + i;
        uint16_t op = w[0] & 0xffff, len = w[0] >> 16;
        if (len == 0 || i + len > words) return NULL;
        uint32_t builtin = op == OP_DECORATE && len >= 4 && w[2] == DECORATION_BUILTIN ? w[3]
                         : op == OP_MEMBER_DECORATE && len >= 5 && w[3] == DECORATION_BUILTIN ? w[4] : 0xffffffff;
        if (op == OP_ENTRY_POINT && len >= 3) {
            last_entry = i + len;
            n_frag += w[1] == MODEL_FRAGMENT;
        }
        if (op == OP_EXECUTION_MODE && len >= 3 &&
            (w[2] == MODE_EARLY_FRAGMENT_TESTS || w[2] == MODE_DEPTH_REPLACING || w[2] == MODE_STENCIL_REF_REPLACING)) return NULL;
        if (op == OP_KILL || op == OP_TERMINATE_INVOCATION || op == OP_DEMOTE_TO_HELPER_INVOCATION ||
            op == OP_IMAGE_WRITE || (op >= OP_ATOMIC_LOAD && op <= OP_ATOMIC_XOR)) return NULL;
        if (builtin == BUILTIN_FRAG_DEPTH || builtin == BUILTIN_SAMPLE_MASK || builtin == BUILTIN_FRAG_STENCIL_REF) return NULL;
        if (op == OP_VARIABLE && len >= 4 && w[3] == SC_STORAGE_BUFFER) return NULL;
        if (op == OP_DECORATE && len >= 3 && w[2] == DECORATION_BUFFER_BLOCK) return NULL;
        i += len;
    }
    if (!n_frag) return NULL;
    uint32_t *out = malloc((words + 3 * n_frag) * sizeof *out);
    if (!out) return NULL;
    size_t o = last_entry;
    memcpy(out, code, last_entry * sizeof *out);
    for (size_t i = 5; i < last_entry; i += code[i] >> 16) {
        if ((code[i] & 0xffff) != OP_ENTRY_POINT || code[i + 1] != MODEL_FRAGMENT) continue;
        out[o++] = 3u << 16 | OP_EXECUTION_MODE;
        out[o++] = code[i + 2];
        out[o++] = MODE_EARLY_FRAGMENT_TESTS;
    }
    memcpy(out + o, code + last_entry, (words - last_entry) * sizeof *out);
    *out_words = words + 3 * n_frag;
    return out;
}

static char *vsc_value;
static pthread_rwlock_t compile_lock = PTHREAD_RWLOCK_INITIALIZER;

static void size_query_setup(void) {
    static const char name[] = "VSC_OPTION=";
    /* An empty value is what this function leaves behind, and what a child process inherits. */
    const char *set = getenv("VSC_OPTION");
    if (vsc_value || !enabled("VIV_NO_SIZE_QUERY_FIX") || (set && *set)) return;
    char *entry = malloc(sizeof name + sizeof "-DCE:off");
    if (!entry) return;
    strcpy(entry, name);
    strcpy(entry + sizeof name - 1, "-DCE:off");
    entry[sizeof name - 1] = '\0';
    if (putenv(entry)) free(entry);
    else vsc_value = entry + sizeof name - 1;
}

static void compile_begin(int size_query) {
    if (!vsc_value) return;
    if (size_query) {
        pthread_rwlock_wrlock(&compile_lock);
        vsc_value[0] = '-';
    } else {
        pthread_rwlock_rdlock(&compile_lock);
    }
}

static void compile_end(int size_query) {
    if (!vsc_value) return;
    if (size_query) vsc_value[0] = '\0';
    pthread_rwlock_unlock(&compile_lock);
}

#define OP_IMAGE 100
#define OP_SAMPLED_IMAGE 86
/* textureSize(sampler2D(tex, smp)) is OpImage of an OpSampledImage under the query. It answers
 * 1x1 even with -DCE:off, and destroying the pipeline then frees a bad pointer in libVSC. Query
 * the image the OpSampledImage was made from instead, which is the form -DCE:off fixes. */
static uint32_t *direct_size_query(const uint32_t *code, size_t words, int *count) {
    *count = 0;
    if (words < 5) return NULL;
    uint32_t bound = code[3];
    uint16_t *def_op = calloc(bound, sizeof *def_op);
    uint32_t *def_arg = calloc(bound, sizeof *def_arg);
    uint32_t *out = NULL;
    for (size_t i = 5; i < words && def_op && def_arg;) {
        uint32_t op = code[i] & 0xffff, len = code[i] >> 16;
        if (!len || i + len > words) break;
        if ((op == OP_IMAGE || op == OP_SAMPLED_IMAGE) && len >= 4 && code[i + 2] < bound) {
            def_op[code[i + 2]] = op;
            def_arg[code[i + 2]] = code[i + 3];
        }
        if ((op == OP_IMAGE_QUERY_SIZE_LOD || op == OP_IMAGE_QUERY_SIZE) && len >= 4) {
            uint32_t q = code[i + 3];
            if (q < bound && def_op[q] == OP_IMAGE && def_arg[q] < bound && def_op[def_arg[q]] == OP_SAMPLED_IMAGE) {
                if (!out && !(out = malloc(words * sizeof *out))) break;
                if (!*count) memcpy(out, code, words * sizeof *out);
                out[i + 3] = def_arg[def_arg[q]];
                ++*count;
            }
        }
        i += len;
    }
    free(def_op);
    free(def_arg);
    if (!*count) {
        free(out);
        return NULL;
    }
    return out;
}

/* Only a size query on an image bound apart from its sampler answers 1x1; one on a combined image
 * sampler answers right, and compiling it with -DCE:off makes a vertex shader that queries an
 * attachment image crash in vkCmdDraw (VIV-17). So skip queries whose image is OpImage of an
 * OpLoad, which is a combined image sampler variable. Anything else, including OpImage of an
 * OpSampledImage or of a function parameter, still counts. The answer is for the whole module: one
 * that has both kinds of query is still compiled with -DCE:off. */
static int has_size_query(const uint32_t *code, size_t words) {
    if (words < 5) return 0;
    uint32_t bound = code[3];
    uint16_t *def_op = calloc(bound, sizeof *def_op);
    uint32_t *def_arg = calloc(bound, sizeof *def_arg);
    int found = 0;
    for (size_t i = 5; i < words && def_op && def_arg && !found;) {
        uint32_t op = code[i] & 0xffff, len = code[i] >> 16;
        if (!len || i + len > words) break;
        if ((op == OP_LOAD || op == OP_IMAGE) && len >= 4 && code[i + 2] < bound) {
            def_op[code[i + 2]] = op;
            def_arg[code[i + 2]] = code[i + 3];
        }
        if ((op == OP_IMAGE_QUERY_SIZE_LOD || op == OP_IMAGE_QUERY_SIZE) && len >= 4) {
            uint32_t img = code[i + 3];
            int combined = img < bound && def_op[img] == OP_IMAGE && def_arg[img] < bound &&
                           def_op[def_arg[img]] == OP_LOAD;
            found = !combined;
        }
        i += len;
    }
    if (!def_op || !def_arg) found = 1; /* out of memory: keep the old, broader behaviour */
    free(def_op);
    free(def_arg);
    return found;
}

static void record_module(VkShaderModule module, const uint32_t *code, size_t words, int size_query) {
    if (words < 5) return;
    uint32_t bound = code[3];
    uint32_t *set = malloc(bound * sizeof *set), *binding = malloc(bound * sizeof *binding);
    if (!set || !binding) {
        free(set);
        free(binding);
        return;
    }
    memset(set, 0xff, bound * sizeof *set);
    memset(binding, 0xff, bound * sizeof *binding);
    for (size_t i = 5; i < words;) {
        const uint32_t *w = code + i;
        uint16_t op = w[0] & 0xffff, len = w[0] >> 16;
        if (len == 0 || i + len > words) break;
        if (op == OP_DECORATE && len == 4 && w[1] < bound) {
            if (w[2] == DECORATION_BINDING) binding[w[1]] = w[3];
            else if (w[2] == DECORATION_DESCRIPTOR_SET) set[w[1]] = w[3];
        }
        i += len;
    }
    struct module_info m = { module, calloc(bound, sizeof *m.bindings), 0 };
    m.size_query = size_query;
    for (uint32_t id = 0; id < bound && m.bindings; id++)
        if (set[id] != 0xffffffff && binding[id] != 0xffffffff)
            m.bindings[m.n++] = (struct binding_ref){ set[id], binding[id] };
    free(set);
    free(binding);
    if (enabled("VIV_SPV_NO_EARLY_TESTS")) m.early_code = early_tests(code, words, &m.early_words);
    pthread_mutex_lock(&layouts_lock);
    PUSH(modules, n_modules, cap_modules, m);
    pthread_mutex_unlock(&layouts_lock);
}

/* VIV-17: a draw crashes when a vertex shader declares an image or sampler that is bound to an
 * image with an attachment usage, even if the shader never reads it. In a module whose entry
 * points are all vertex shaders, drop UniformConstant variables nothing refers to, with their
 * names, decorations and entry-point interface slots. Any other word equal to the id counts as a
 * use, so a coincidental literal only keeps a variable. */
#define MODEL_VERTEX 0
#define OP_DECORATE_ID 332
#define OP_DECORATE_STRING 5632
static int annotates(uint32_t op) {
    return op == OP_NAME || op == OP_DECORATE || op == OP_DECORATE_ID || op == OP_DECORATE_STRING;
}

static uint32_t *strip_vertex_decls(const uint32_t *code, size_t *words_io, int *count) {
    size_t words = *words_io;
    *count = 0;
    if (words < 5) return NULL;
    uint32_t bound = code[3];
    int n_entry = 0;
    for (size_t i = 5; i < words;) {
        uint32_t op = code[i] & 0xffff, len = code[i] >> 16;
        if (!len || i + len > words) return NULL;
        if (op == OP_ENTRY_POINT) {
            if (len < 3 || code[i + 1] != MODEL_VERTEX) return NULL;
            n_entry++;
        }
        i += len;
    }
    if (!n_entry) return NULL;
    unsigned char *cand = calloc(bound, 1);
    if (!cand) return NULL;
    for (size_t i = 5; i < words; i += code[i] >> 16)
        if ((code[i] & 0xffff) == OP_VARIABLE && (code[i] >> 16) >= 4 && code[i + 2] < bound &&
            code[i + 3] == SC_UNIFORM_CONSTANT)
            cand[code[i + 2]] = 1;
    for (size_t i = 5; i < words; i += code[i] >> 16) {
        uint32_t op = code[i] & 0xffff, len = code[i] >> 16;
        if (op == OP_ENTRY_POINT || annotates(op)) continue;
        for (uint32_t k = 1; k < len; k++) {
            uint32_t id = code[i + k];
            if (id >= bound || !cand[id]) continue;
            if (op == OP_VARIABLE && k == 2) continue; /* its own result id */
            cand[id] = 0;
        }
    }
    int n = 0;
    for (uint32_t id = 0; id < bound; id++) n += cand[id];
    if (!n) {
        free(cand);
        return NULL;
    }
    uint32_t *out = malloc(words * sizeof *out);
    if (!out) {
        free(cand);
        return NULL;
    }
    memcpy(out, code, 5 * sizeof *out);
    size_t o = 5;
    for (size_t i = 5; i < words;) {
        const uint32_t *w = code + i;
        uint32_t op = w[0] & 0xffff, len = w[0] >> 16;
        i += len;
        if (op == OP_VARIABLE && len >= 4 && w[2] < bound && cand[w[2]]) continue;
        if (annotates(op) && len >= 2 && w[1] < bound && cand[w[1]]) continue;
        if (op == OP_ENTRY_POINT) {
            size_t start = o, k = 3;
            while (k < len && (w[k] & 0xff000000) && (w[k] & 0xff0000) && (w[k] & 0xff00) && (w[k] & 0xff)) k++;
            k++; /* the word holding the name's terminating NUL */
            memcpy(out + o, w, (k < len ? k : len) * sizeof *out);
            o += k < len ? k : len;
            for (; k < len; k++)
                if (!(w[k] < bound && cand[w[k]])) out[o++] = w[k];
            out[start] = (uint32_t)(o - start) << 16 | op;
            continue;
        }
        memcpy(out + o, w, len * sizeof *out);
        o += len;
    }
    free(cand);
    *words_io = o;
    *count = n;
    return out;
}

/* A fragment shader that reads a texture at a gl_FragCoord flipped by a uniform, and works the
 * flipped position out again twice or more, has its whole draw mirrored top to bottom, scissor
 * included. Skia writes such shaders for a dithered gradient under a rounded clip. The position
 * has to be one value all the way to the last instruction, so turn every repeat within a block
 * into an OpCopyObject of the first. Nothing else is edited: ids, uses and decorations stay.
 * Only modules that load FragCoord more than once are touched. Comparisons are left alone, as
 * VIV-19 crashes when the result of one is used twice. */
#define OP_COPY_OBJECT 83
#define DECORATION_RELAXED_PRECISION 0
#define DECORATION_BUFFER_BLOCK 3
#define DECORATION_BUILTIN 11
#define BUILTIN_FRAG_COORD 15
#define MODEL_FRAGMENT 4
#define SEEN_BUCKETS 256

struct seen_ins {
    size_t at;
    uint32_t next; /* index + 1 in the same bucket */
};

/* The words of a side-effect-free instruction that are ids: [3, end); 0 for any other opcode. */
static uint32_t pure_ids(uint32_t op, uint32_t len) {
    switch (op) {
    case OP_LOAD: return len == 4 ? 4 : 0; /* no memory operands */
    case OP_COMPOSITE_EXTRACT: return len > 4 ? 4 : 0;
    case 79: return len > 5 ? 5 : 0; /* OpVectorShuffle */
    case OP_ACCESS_CHAIN: case OP_IN_BOUNDS_ACCESS_CHAIN: case OP_COMPOSITE_CONSTRUCT:
    case 127: /* OpFNegate */ case OP_F_ADD: case OP_F_SUB: case 133: /* OpFMul */
    case OP_VECTOR_TIMES_SCALAR: case 145: /* OpMatrixTimesVector */
        return len > 3 ? len : 0;
    default: return 0;
    }
}

static uint32_t *merge_repeats(const uint32_t *code, size_t *words_io, int *count) {
    size_t words = *words_io, o = 5;
    *count = 0;
    if (words < 5) return NULL;
    uint32_t bound = code[3], frag_coord = 0, n_seen = 0, bucket[SEEN_BUCKETS] = {0};
    int loads = 0, fragment = 0, buffer_block = 0, in_fn = 0, n = 0;
    for (size_t i = 5; i < words;) {
        const uint32_t *w = &code[i];
        uint32_t op = w[0] & 0xffff, len = w[0] >> 16;
        if (!len || i + len > words) return NULL;
        if (op == OP_ENTRY_POINT && len > 1 && w[1] == MODEL_FRAGMENT) fragment = 1;
        if (op == OP_DECORATE && len == 4 && w[2] == DECORATION_BUILTIN && w[3] == BUILTIN_FRAG_COORD) frag_coord = w[1];
        if (op == OP_DECORATE && len == 3 && w[2] == DECORATION_BUFFER_BLOCK) buffer_block = 1;
        if (op == OP_LOAD && len == 4 && frag_coord && w[3] == frag_coord) loads++;
        i += len;
    }
    if (!fragment || loads < 2) return NULL;
    /* same[id]: the id it repeats. deco: 1 relaxed, 2 anything else. */
    uint32_t *same = malloc(bound * sizeof *same);
    unsigned char *deco = calloc(bound, 1), *constant = calloc(bound, 1);
    struct seen_ins *seen = malloc((words / 4 + 1) * sizeof *seen);
    uint32_t *out = malloc(words * sizeof *out);
    if (!same || !deco || !constant || !seen || !out) goto fail;
    for (uint32_t id = 0; id < bound; id++) same[id] = id;
    memcpy(out, code, 5 * sizeof *out);
    for (size_t i = 5; i < words;) {
        const uint32_t *w = &code[i];
        uint32_t op = w[0] & 0xffff, len = w[0] >> 16, ids = 0;
        i += len;
        memcpy(&out[o], w, len * sizeof *out);
        if (op == OP_DECORATE && len > 2 && w[1] < bound)
            deco[w[1]] |= w[2] == DECORATION_RELAXED_PRECISION ? 1 : 2;
        else if (op == OP_VARIABLE && len >= 4 && w[2] < bound)
            /* Input, PushConstant, or Uniform, which nothing writes unless it is an old-style
             * storage buffer. */
            constant[w[2]] = w[3] == 1 || w[3] == 9 || (w[3] == 2 && !buffer_block);
        else if (op == OP_FUNCTION)
            in_fn = 1;
        else if (op == OP_LABEL) {
            n_seen = 0;
            memset(bucket, 0, sizeof bucket);
        }
        if (in_fn) ids = pure_ids(op, len);
        if (ids) {
            uint32_t h = w[0] * 31 + w[1];
            for (uint32_t k = 1; k < ids; k++) if (w[k] >= bound) goto fail;
            if ((op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN) && constant[w[3]]) constant[w[2]] = 1;
            if ((op == OP_LOAD && !constant[w[3]]) || (deco[w[2]] & 2)) ids = 0;
            for (uint32_t k = 3; k < len; k++) h = h * 31 + (k < ids ? same[w[k]] : w[k]);
            uint32_t *b = &bucket[(h ^ h >> 13) % SEEN_BUCKETS], j = ids ? *b : 0;
            for (; j; j = seen[j - 1].next) {
                const uint32_t *v = &code[seen[j - 1].at];
                uint32_t k = 3;
                if (v[0] != w[0] || v[1] != w[1] || deco[v[2]] != deco[w[2]]) continue;
                while (k < len && (k < ids ? same[v[k]] == same[w[k]] : v[k] == w[k])) k++;
                if (k == len) break;
            }
            if (j) same[w[2]] = code[seen[j - 1].at + 2];
            if (j && op != OP_ACCESS_CHAIN && op != OP_IN_BOUNDS_ACCESS_CHAIN) { /* a pointer needs no copy */
                out[o] = 4u << 16 | OP_COPY_OBJECT;
                out[o + 3] = same[w[2]];
                len = 4;
                n++;
            } else if (ids && !j) {
                seen[n_seen] = (struct seen_ins){ (size_t)(w - code), *b };
                *b = ++n_seen;
            }
        }
        o += len;
    }
    if (n) {
        *words_io = o;
        *count = n;
        goto done;
    }
fail:
    free(out);
    out = NULL;
done:
    free(same); free(deco); free(constant); free(seen);
    return out;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo *info,
                         const VkAllocationCallbacks *alloc, VkShaderModule *module) {
    PFN_vkCreateShaderModule next =
        (PFN_vkCreateShaderModule)next_gdpa(device, "vkCreateShaderModule");
    size_t words = info->codeSize / 4, orig_words = words;
    int nmix = 0;
    uint32_t *pre = enabled("VIV_SPV_NO_MIX") ? premix(info->pCode, &words, &nmix) : NULL;
    const uint32_t *cur = pre ? pre : info->pCode;
    struct plan p;
    int ok = analyze(cur, words, &p);
    p.mix_needed = nmix > 0;
    int need = ok && (p.inline_needed || p.simplify_needed || p.strip_needed || p.mix_needed || p.chain_needed);
    spv_binary rewritten = need ? rewrite(cur, words, &p) : NULL;
    free(p.code);
    free(pre);
    if (need && !rewritten)
        fprintf(stderr, "viv_spv_inline: rewrite failed, passing module through (%zu words)\n", orig_words);
    const uint32_t *fin = rewritten ? rewritten->code : info->pCode;
    size_t fin_words = rewritten ? rewritten->wordCount : orig_words;
    int nunload = 0;
    uint32_t *un = enabled("VIV_SPV_NO_UNLOAD") ? unload(fin, &fin_words, &nunload) : NULL;
    if (un) fin = un;
    int ndecl = 0;
    uint32_t *vd = enabled("VIV_SPV_NO_VS_DECL_STRIP") ? strip_vertex_decls(fin, &fin_words, &ndecl) : NULL;
    if (vd) fin = vd;
    int nsize = 0;
    uint32_t *dq = enabled("VIV_NO_SIZE_QUERY_FIX") ? direct_size_query(fin, fin_words, &nsize) : NULL;
    if (dq) fin = dq;
    int nrepeat = 0;
    uint32_t *mr = enabled("VIV_SPV_NO_MERGE_REPEATS") ? merge_repeats(fin, &fin_words, &nrepeat) : NULL;
    if (mr) fin = mr;
    if (debug() && fin != info->pCode)
        fprintf(stderr, "viv_spv_inline: rewrote module %zu -> %zu words (inline=%d simplify=%d strip=%d mix=%d chain=%d unload=%d vsdecl=%d size=%d repeats=%d)\n",
                orig_words, fin_words, p.inline_needed, p.simplify_needed, p.strip_needed, nmix, p.chain_needed, nunload, ndecl, nsize, nrepeat);
    VkShaderModuleCreateInfo patched = *info;
    patched.codeSize = fin_words * 4;
    patched.pCode = fin;
    int size_query = has_size_query(fin, fin_words);
    compile_begin(size_query);
    VkResult r = next(device, &patched, alloc, module);
    compile_end(size_query);
    if (r == VK_SUCCESS) record_module(*module, fin, fin_words, size_query);
    if (rewritten) spvBinaryDestroy(rewritten);
    free(un);
    free(vd);
    free(dq);
    free(mr);
    return r;
}

static VKAPI_ATTR void VKAPI_CALL
layer_DestroyShaderModule(VkDevice device, VkShaderModule module, const VkAllocationCallbacks *alloc) {
    PFN_vkDestroyShaderModule next = (PFN_vkDestroyShaderModule)next_gdpa(device, "vkDestroyShaderModule");
    VkShaderModule early = VK_NULL_HANDLE;
    pthread_mutex_lock(&layouts_lock);
    for (size_t i = 0; i < n_modules; i++)
        if (modules[i].module == module) {
            early = modules[i].early;
            free(modules[i].bindings);
            free(modules[i].early_code);
            modules[i] = modules[--n_modules];
            break;
        }
    pthread_mutex_unlock(&layouts_lock);
    if (early) next(device, early, NULL);
    next(device, module, alloc);
}

static struct module_info *find_module(VkShaderModule module) {
    for (size_t i = 0; module && i < n_modules; i++)
        if (modules[i].module == module) return &modules[i];
    return NULL;
}

static VkShaderModule early_module(VkDevice device, VkShaderModule module) {
    VkShaderModuleCreateInfo ci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    VkShaderModule early = VK_NULL_HANDLE, made = VK_NULL_HANDLE;
    pthread_mutex_lock(&layouts_lock);
    struct module_info *m = find_module(module);
    if (m) {
        early = m->early;
        ci.pCode = m->early_code;
        ci.codeSize = m->early_words * 4;
    }
    pthread_mutex_unlock(&layouts_lock);
    if (early || !ci.pCode) return early;
    if (((PFN_vkCreateShaderModule)next_gdpa(device, "vkCreateShaderModule"))(device, &ci, NULL, &made) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    pthread_mutex_lock(&layouts_lock);
    m = find_module(module);
    if (m && !m->early) {
        m->early = made;
        made = VK_NULL_HANDLE;
    }
    early = m ? m->early : VK_NULL_HANDLE;
    pthread_mutex_unlock(&layouts_lock);
    if (made) ((PFN_vkDestroyShaderModule)next_gdpa(device, "vkDestroyShaderModule"))(device, made, NULL);
    return early;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateDescriptorSetLayout(VkDevice device, const VkDescriptorSetLayoutCreateInfo *info,
                                const VkAllocationCallbacks *alloc, VkDescriptorSetLayout *layout) {
    VkResult r = ((PFN_vkCreateDescriptorSetLayout)next_gdpa(device, "vkCreateDescriptorSetLayout"))(device, info, alloc, layout);
    if (r != VK_SUCCESS) return r;
    struct set_info s = { *layout, info->flags, NULL, NULL, info->bindingCount };
    s.bindings = calloc(s.n ? s.n : 1, sizeof *s.bindings);
    size_t n_samplers = 0;
    /* pImmutableSamplers means something for these two types only; for any other the
     * application may leave it uninitialized. */
#define HAS_SAMPLERS(b) ((b).pImmutableSamplers && ((b).descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER || \
                                                   (b).descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER))
    for (uint32_t i = 0; i < s.n; i++)
        if (HAS_SAMPLERS(info->pBindings[i])) n_samplers += info->pBindings[i].descriptorCount;
    s.samplers = calloc(n_samplers ? n_samplers : 1, sizeof *s.samplers);
    if (!s.bindings || !s.samplers) {
        free(s.bindings);
        free(s.samplers);
        return r;
    }
    n_samplers = 0;
    for (uint32_t i = 0; i < s.n; i++) {
        s.bindings[i] = info->pBindings[i];
        if (!HAS_SAMPLERS(s.bindings[i])) s.bindings[i].pImmutableSamplers = NULL;
        if (s.bindings[i].pImmutableSamplers) {
            memcpy(s.samplers + n_samplers, s.bindings[i].pImmutableSamplers, s.bindings[i].descriptorCount * sizeof *s.samplers);
            s.bindings[i].pImmutableSamplers = s.samplers + n_samplers;
            n_samplers += s.bindings[i].descriptorCount;
        }
    }
#undef HAS_SAMPLERS
    pthread_mutex_lock(&layouts_lock);
    push_set(s);
    pthread_mutex_unlock(&layouts_lock);
    return r;
}

static VKAPI_ATTR void VKAPI_CALL
layer_DestroyDescriptorSetLayout(VkDevice device, VkDescriptorSetLayout layout, const VkAllocationCallbacks *alloc) {
    pthread_mutex_lock(&layouts_lock);
    for (size_t i = 0; i < n_sets; i++)
        if (sets[i].layout == layout) {
            free(sets[i].bindings);
            free(sets[i].samplers);
            sets[i] = sets[--n_sets];
            break;
        }
    pthread_mutex_unlock(&layouts_lock);
    ((PFN_vkDestroyDescriptorSetLayout)next_gdpa(device, "vkDestroyDescriptorSetLayout"))(device, layout, alloc);
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreatePipelineLayout(VkDevice device, const VkPipelineLayoutCreateInfo *info,
                           const VkAllocationCallbacks *alloc, VkPipelineLayout *layout) {
    VkResult r = ((PFN_vkCreatePipelineLayout)next_gdpa(device, "vkCreatePipelineLayout"))(device, info, alloc, layout);
    if (r != VK_SUCCESS) return r;
    struct pipeline_layout_info p = { *layout, info->flags, NULL, info->setLayoutCount, NULL, info->pushConstantRangeCount };
    p.sets = calloc(p.n_sets ? p.n_sets : 1, sizeof *p.sets);
    p.push = calloc(p.n_push ? p.n_push : 1, sizeof *p.push);
    memcpy(p.sets, info->pSetLayouts, p.n_sets * sizeof *p.sets);
    memcpy(p.push, info->pPushConstantRanges, p.n_push * sizeof *p.push);
    pthread_mutex_lock(&layouts_lock);
    push_pipeline_layout(p);
    pthread_mutex_unlock(&layouts_lock);
    return r;
}

static VKAPI_ATTR void VKAPI_CALL
layer_DestroyPipelineLayout(VkDevice device, VkPipelineLayout layout, const VkAllocationCallbacks *alloc) {
    pthread_mutex_lock(&layouts_lock);
    for (size_t i = 0; i < n_pipeline_layouts; i++)
        if (pipeline_layouts[i].layout == layout) {
            free(pipeline_layouts[i].sets);
            free(pipeline_layouts[i].push);
            pipeline_layouts[i] = pipeline_layouts[--n_pipeline_layouts];
            break;
        }
    pthread_mutex_unlock(&layouts_lock);
    ((PFN_vkDestroyPipelineLayout)next_gdpa(device, "vkDestroyPipelineLayout"))(device, layout, alloc);
}

static int module_uses(const struct module_info *m, uint32_t set, uint32_t binding) {
    for (uint32_t i = 0; i < m->n; i++)
        if (m->bindings[i].set == set && m->bindings[i].binding == binding) return 1;
    return 0;
}

static VkPipelineLayout trimmed_layout(VkDevice device, const VkGraphicsPipelineCreateInfo *info) {
    const struct module_info *stage[8];
    uint32_t n_stage = 0;
    VkPipelineLayout result = VK_NULL_HANDLE;
    pthread_mutex_lock(&layouts_lock);
    for (uint32_t i = 0; i < info->stageCount && n_stage < 8; i++)
        for (size_t j = 0; j < n_modules; j++)
            if (modules[j].module == info->pStages[i].module) stage[n_stage++] = &modules[j];
    const struct pipeline_layout_info *pl = NULL;
    for (size_t i = 0; i < n_pipeline_layouts; i++)
        if (pipeline_layouts[i].layout == info->layout) pl = &pipeline_layouts[i];
    if (!pl || n_stage != info->stageCount || pl->n_sets > 16) goto out;

    VkDescriptorSetLayout new_sets[16];
    int changed = 0;
    for (uint32_t s = 0; s < pl->n_sets && s < 16; s++) {
        const struct set_info *set = NULL;
        for (size_t i = 0; i < n_sets; i++)
            if (sets[i].layout == pl->sets[s]) set = &sets[i];
        new_sets[s] = pl->sets[s];
        if (!set) continue;
        VkDescriptorSetLayoutBinding *b = malloc((set->n ? set->n : 1) * sizeof *b);
        if (!b) continue;
        int unused = 0;
        for (uint32_t i = 0; i < set->n; i++) {
            b[i] = set->bindings[i];
            int used = 0;
            for (uint32_t k = 0; k < n_stage; k++) used |= module_uses(stage[k], s, b[i].binding);
            if (!used && (b[i].stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS)) {
                b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                unused++;
            }
        }
        if (unused) {
            VkDescriptorSetLayoutCreateInfo ci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, set->flags, set->n, b };
            if (((PFN_vkCreateDescriptorSetLayout)next_gdpa(device, "vkCreateDescriptorSetLayout"))(device, &ci, NULL, &new_sets[s]) == VK_SUCCESS)
                changed++;
            else
                new_sets[s] = pl->sets[s];
        }
        free(b);
    }
    if (changed) {
        VkPipelineLayoutCreateInfo ci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, pl->flags,
                                          pl->n_sets, new_sets, pl->n_push, pl->push };
        if (((PFN_vkCreatePipelineLayout)next_gdpa(device, "vkCreatePipelineLayout"))(device, &ci, NULL, &result) != VK_SUCCESS)
            result = VK_NULL_HANDLE;
    }
out:
    pthread_mutex_unlock(&layouts_lock);
    return result;
}

#define HAVE_VIEWPORT 0x01
#define HAVE_SCISSOR 0x02
#define HAVE_BLEND 0x04
#define HAVE_STENCIL_REF 0x08
#define HAVE_STENCIL_CMP 0x10
#define HAVE_STENCIL_WR 0x20
#define HAVE_DEPTH_BIAS 0x40
#define HAVE_LINE_WIDTH 0x80
#define HAVE_DEPTH_BOUNDS 0x100

struct pipe_info {
    struct pipe_info *next;
    VkPipeline pipeline;
    uint32_t dynamic;
    int size_query;
};

static pthread_mutex_t pipes_lock = PTHREAD_MUTEX_INITIALIZER;
static struct pipe_info *pipes;

static uint32_t dynamic_bit(VkDynamicState d) {
    switch (d) {
    case VK_DYNAMIC_STATE_VIEWPORT: return HAVE_VIEWPORT;
    case VK_DYNAMIC_STATE_SCISSOR: return HAVE_SCISSOR;
    case VK_DYNAMIC_STATE_BLEND_CONSTANTS: return HAVE_BLEND;
    case VK_DYNAMIC_STATE_STENCIL_REFERENCE: return HAVE_STENCIL_REF;
    case VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK: return HAVE_STENCIL_CMP;
    case VK_DYNAMIC_STATE_STENCIL_WRITE_MASK: return HAVE_STENCIL_WR;
    case VK_DYNAMIC_STATE_DEPTH_BIAS: return HAVE_DEPTH_BIAS;
    case VK_DYNAMIC_STATE_LINE_WIDTH: return HAVE_LINE_WIDTH;
    case VK_DYNAMIC_STATE_DEPTH_BOUNDS: return HAVE_DEPTH_BOUNDS;
    default: return 0;
    }
}

static int any_size_query;

static int pipelines_size_query(uint32_t count, const VkGraphicsPipelineCreateInfo *infos) {
    int found = 0;
    pthread_mutex_lock(&layouts_lock);
    for (uint32_t i = 0; i < count; i++)
        for (uint32_t s = 0; s < infos[i].stageCount; s++) {
            struct module_info *m = find_module(infos[i].pStages[s].module);
            if (m && m->size_query) found = 1;
        }
    pthread_mutex_unlock(&layouts_lock);
    return found;
}

static void note_pipelines(uint32_t count, const VkGraphicsPipelineCreateInfo *infos, const VkPipeline *pipelines) {
    for (uint32_t i = 0; i < count; i++) {
        struct pipe_info *p = pipelines[i] ? calloc(1, sizeof *p) : NULL;
        if (!p) continue;
        const VkPipelineDynamicStateCreateInfo *d = infos[i].pDynamicState;
        for (uint32_t k = 0; d && k < d->dynamicStateCount; k++) p->dynamic |= dynamic_bit(d->pDynamicStates[k]);
        p->pipeline = pipelines[i];
        p->size_query = pipelines_size_query(1, &infos[i]);
        if (p->size_query) any_size_query = 1;
        pthread_mutex_lock(&pipes_lock);
        p->next = pipes;
        pipes = p;
        pthread_mutex_unlock(&pipes_lock);
    }
}

static uint32_t pipeline_dynamic(VkPipeline pipeline) {
    pthread_mutex_lock(&pipes_lock);
    struct pipe_info *p = pipes;
    while (p && p->pipeline != pipeline) p = p->next;
    uint32_t dynamic = p ? p->dynamic : ~0u;
    pthread_mutex_unlock(&pipes_lock);
    return dynamic;
}

static int pipeline_size_query(VkPipeline pipeline) {
    pthread_mutex_lock(&pipes_lock);
    struct pipe_info *p = pipes;
    while (p && p->pipeline != pipeline) p = p->next;
    int size_query = p ? p->size_query : 0;
    pthread_mutex_unlock(&pipes_lock);
    return size_query;
}

static void forget_pipelines(VkPipeline pipeline) {
    pthread_mutex_lock(&pipes_lock);
    for (struct pipe_info **p = &pipes; *p;) {
        struct pipe_info *dead = *p;
        if (pipeline && dead->pipeline != pipeline) { p = &dead->next; continue; }
        *p = dead->next;
        free(dead);
    }
    pthread_mutex_unlock(&pipes_lock);
}

static int pass_has_ds(VkRenderPass pass, uint32_t subpass);

static VkGraphicsPipelineCreateInfo *early_infos(VkDevice device, uint32_t count, const VkGraphicsPipelineCreateInfo *infos) {
    VkGraphicsPipelineCreateInfo *out = NULL;
    for (uint32_t i = 0; i < count; i++) {
        const VkGraphicsPipelineCreateInfo *in = &infos[i];
        const VkPipelineMultisampleStateCreateInfo *ms = in->pMultisampleState;
        if (!in->pRasterizationState || in->pRasterizationState->rasterizerDiscardEnable || !ms ||
            ms->rasterizationSamples == VK_SAMPLE_COUNT_1_BIT || ms->alphaToCoverageEnable ||
            !pass_has_ds(in->renderPass, in->subpass)) continue;
        for (uint32_t s = 0; s < in->stageCount; s++) {
            VkShaderModule early = in->pStages[s].stage == VK_SHADER_STAGE_FRAGMENT_BIT ? early_module(device, in->pStages[s].module) : VK_NULL_HANDLE;
            if (!early) continue;
            if (!out) {
                if (!(out = malloc(count * sizeof *out))) return NULL;
                memcpy(out, infos, count * sizeof *out);
            }
            VkPipelineShaderStageCreateInfo *stages = malloc(in->stageCount * sizeof *stages);
            if (!stages) break;
            memcpy(stages, in->pStages, in->stageCount * sizeof *stages);
            stages[s].module = early;
            out[i].pStages = stages;
            if (debug()) fprintf(stderr, "viv_spv_inline: early fragment tests for a multisampled depth/stencil pipeline\n");
            break;
        }
    }
    return out;
}

static void free_early_infos(uint32_t count, const VkGraphicsPipelineCreateInfo *infos, VkGraphicsPipelineCreateInfo *early) {
    for (uint32_t i = 0; early && i < count; i++)
        if (early[i].pStages != infos[i].pStages) free((void *)early[i].pStages);
    free(early);
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateGraphicsPipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                              const VkGraphicsPipelineCreateInfo *infos, const VkAllocationCallbacks *alloc,
                              VkPipeline *pipelines) {
    PFN_vkCreateGraphicsPipelines next = (PFN_vkCreateGraphicsPipelines)next_gdpa(device, "vkCreateGraphicsPipelines");
    int size_query = pipelines_size_query(count, infos);
    compile_begin(size_query);
    VkGraphicsPipelineCreateInfo *early = early_infos(device, count, infos);
    const VkGraphicsPipelineCreateInfo *use = early ? early : infos;
    VkResult r = next(device, cache, count, use, alloc, pipelines);
    if (r != VK_ERROR_INVALID_SHADER_NV || !enabled("VIV_NO_LAYOUT_TRIM")) {
        compile_end(size_query);
        note_pipelines(count, infos, pipelines);
        free_early_infos(count, infos, early);
        return r;
    }
    r = VK_SUCCESS;
    for (uint32_t i = 0; i < count; i++) {
        if (pipelines[i] != VK_NULL_HANDLE) continue;
        VkGraphicsPipelineCreateInfo patched = use[i];
        patched.layout = trimmed_layout(device, &infos[i]);
        VkResult one = patched.layout ? next(device, cache, 1, &patched, alloc, &pipelines[i]) : VK_ERROR_INVALID_SHADER_NV;
        if (debug())
            fprintf(stderr, "viv_spv_inline: pipeline retry with trimmed layout -> %d\n", one);
        if (one != VK_SUCCESS) r = one;
    }
    compile_end(size_query);
    note_pipelines(count, infos, pipelines);
    free_early_infos(count, infos, early);
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateComputePipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                             const VkComputePipelineCreateInfo *infos, const VkAllocationCallbacks *alloc,
                             VkPipeline *pipelines) {
    PFN_vkCreateComputePipelines next = (PFN_vkCreateComputePipelines)next_gdpa(device, "vkCreateComputePipelines");
    int size_query = 0;
    pthread_mutex_lock(&layouts_lock);
    for (uint32_t i = 0; i < count; i++) {
        struct module_info *m = find_module(infos[i].stage.module);
        if (m && m->size_query) size_query = 1;
    }
    pthread_mutex_unlock(&layouts_lock);
    compile_begin(size_query);
    VkResult r = next(device, cache, count, infos, alloc, pipelines);
    compile_end(size_query);
    for (uint32_t i = 0; size_query && i < count; i++) {
        struct pipe_info *p = pipelines[i] ? calloc(1, sizeof *p) : NULL;
        if (!p) continue;
        p->pipeline = pipelines[i];
        p->size_query = 1;
        any_size_query = 1;
        pthread_mutex_lock(&pipes_lock);
        p->next = pipes;
        pipes = p;
        pthread_mutex_unlock(&pipes_lock);
    }
    return r;
}

struct image_info {
    VkImage image;
    uint32_t mip_levels;
    uint32_t array_layers;
    int padded;
};

static pthread_mutex_t images_lock = PTHREAD_MUTEX_INITIALIZER;
static struct image_info *images;
static size_t n_images, cap_images;

/* VIV-17: vkCmdDraw crashes when a vertex shader reads an image that has tile status, which is
 * what an attachment usage gives it. The first vertex sampler is slot 31; binding a view of one
 * level and one layer there sets bit 31 of a mask the driver then walks with an arithmetic shift,
 * so the walk never ends and runs off its tables. A view of more than one level takes another
 * path, which resolves the tile status first and never touches the mask.
 *
 * So give every sampled single-level attachment image a second level the application does not
 * know about, make a two-level twin of each of its views, and write the twin into descriptors of
 * bindings the vertex stage can see. Fragment-only bindings and attachments keep the real view.
 * VIV_NO_VS_TS_FIX turns it off.
 * Limits:
 *  - an image of 1x1, or one whose create info carries a pNext chain (external memory, a DRM
 *    modifier, a format list), gets no hidden level and so no fix;
 *  - only writes through vkUpdateDescriptorSets are covered: not its copies, update templates
 *    or push descriptors;
 *  - the hidden level is kept out of reach by also swapping a combined image sampler's sampler
 *    for a twin that reads level 0 only; a sampler bound apart from the image, or an immutable
 *    one, or one whose create info carries a pNext chain, is not swapped, so there a
 *    mip-filtered minified read can reach the unwritten level;
 *  - an image the application made with more levels, read through a one-level view, is left. */
static VkPhysicalDevice g_phys;
static PFN_vkGetPhysicalDeviceImageFormatProperties g_image_format_props;

/* A small open-addressing map from a handle to two handles. */
struct hmap {
    struct { uint64_t k, a, b; } *e;
    size_t cap, used;
};
#define HMAP_TOMB UINT64_MAX
static pthread_mutex_t hmap_lock = PTHREAD_MUTEX_INITIALIZER;
static struct hmap twin_views; /* view -> two-level twin */
static struct hmap vs_sets;    /* descriptor set with a vertex-visible image binding -> layout, pool */
static struct hmap lod_samplers; /* sampler that can leave level 0 -> level-0-only twin (made on first use), its create info */
static unsigned long n_padded, n_twin_writes; /* for VIV_SPV_INLINE_DEBUG */

static size_t hmap_slot(const struct hmap *m, uint64_t k) {
    return (size_t)((k * 0x9E3779B97F4A7C15ull) >> 20) & (m->cap - 1);
}

/* 0 and HMAP_TOMB mark empty and deleted slots and are never keys. Returns 0 if it could not store. */
static int hmap_put(struct hmap *m, uint64_t k, uint64_t a, uint64_t b) {
    if (!k || k == HMAP_TOMB) return 0;
    if ((m->used + 1) * 2 > m->cap) {
        /* `used` counts tombstones too; size the new table from what is live. */
        size_t live = 0, cap = 256;
        for (size_t i = 0; i < m->cap; i++) live += m->e[i].k && m->e[i].k != HMAP_TOMB;
        while (cap < (live + 1) * 4) cap *= 2;
        struct hmap grown = { calloc(cap, sizeof *grown.e), cap, 0 };
        if (!grown.e) return 0;
        for (size_t i = 0; i < m->cap; i++)
            if (m->e[i].k && m->e[i].k != HMAP_TOMB) hmap_put(&grown, m->e[i].k, m->e[i].a, m->e[i].b);
        free(m->e);
        *m = grown;
    }
    size_t i = hmap_slot(m, k), free_at = SIZE_MAX;
    for (; m->e[i].k; i = (i + 1) & (m->cap - 1)) {
        if (m->e[i].k == k) break;
        if (m->e[i].k == HMAP_TOMB && free_at == SIZE_MAX) free_at = i;
    }
    if (m->e[i].k != k && free_at != SIZE_MAX) i = free_at;
    if (!m->e[i].k) m->used++;
    m->e[i].k = k;
    m->e[i].a = a;
    m->e[i].b = b;
    return 1;
}

static int hmap_get(const struct hmap *m, uint64_t k, uint64_t *a, uint64_t *b) {
    if (!m->cap || !k || k == HMAP_TOMB) return 0;
    for (size_t i = hmap_slot(m, k); m->e[i].k; i = (i + 1) & (m->cap - 1))
        if (m->e[i].k == k) {
            if (a) *a = m->e[i].a;
            if (b) *b = m->e[i].b;
            return 1;
        }
    return 0;
}

static void hmap_del(struct hmap *m, uint64_t k) {
    if (!m->cap || !k || k == HMAP_TOMB) return;
    for (size_t i = hmap_slot(m, k); m->e[i].k; i = (i + 1) & (m->cap - 1))
        if (m->e[i].k == k) {
            m->e[i].k = HMAP_TOMB;
            return;
        }
}

_Static_assert(sizeof(void *) == 8, "handles are stored as 64-bit keys");
#define H(x) ((uint64_t)(uintptr_t)(x))

static int want_second_level(const VkImageCreateInfo *info) {
    if (!enabled("VIV_NO_VS_TS_FIX") || !g_image_format_props || info->tiling != VK_IMAGE_TILING_OPTIMAL ||
        info->imageType != VK_IMAGE_TYPE_2D || info->samples != VK_SAMPLE_COUNT_1_BIT || info->mipLevels != 1 ||
        (info->extent.width < 2 && info->extent.height < 2) ||
        !(info->usage & VK_IMAGE_USAGE_SAMPLED_BIT) ||
        !(info->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)))
        return 0;
    /* External memory, a DRM modifier or a swapchain fixes the image's layout: leave any image
     * that says more than the plain create info alone. */
    if (info->pNext) return 0;
    VkImageFormatProperties p;
    return g_image_format_props(g_phys, info->format, info->imageType, info->tiling, info->usage, info->flags, &p) ==
               VK_SUCCESS && p.maxMipLevels >= 2;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateImage(VkDevice device, const VkImageCreateInfo *info, const VkAllocationCallbacks *alloc, VkImage *image) {
    PFN_vkCreateImage next = (PFN_vkCreateImage)next_gdpa(device, "vkCreateImage");
    VkResult r = VK_ERROR_UNKNOWN;
    int padded = 0;
    if (want_second_level(info)) {
        VkImageCreateInfo two = *info;
        two.mipLevels = 2;
        r = next(device, &two, alloc, image);
        padded = r == VK_SUCCESS;
        if (padded && debug())
            fprintf(stderr, "viv_spv_inline: hidden level on %ux%u format %d usage 0x%x (%lu so far)\n",
                    info->extent.width, info->extent.height, info->format, info->usage,
                    __atomic_add_fetch(&n_padded, 1, __ATOMIC_RELAXED));
    }
    if (r != VK_SUCCESS) r = next(device, info, alloc, image);
    if (r != VK_SUCCESS) return r;
    pthread_mutex_lock(&images_lock);
    if (n_images == cap_images) {
        size_t cap = cap_images ? cap_images * 2 : 256;
        struct image_info *grown = realloc(images, cap * sizeof *grown);
        if (grown) {
            images = grown;
            cap_images = cap;
        }
    }
    if (n_images < cap_images)
        images[n_images++] = (struct image_info){ *image, info->mipLevels, info->arrayLayers, padded };
    pthread_mutex_unlock(&images_lock);
    return r;
}

static VKAPI_ATTR void VKAPI_CALL
layer_DestroyImage(VkDevice device, VkImage image, const VkAllocationCallbacks *alloc) {
    pthread_mutex_lock(&images_lock);
    for (size_t i = 0; i < n_images; i++)
        if (images[i].image == image) {
            images[i] = images[--n_images];
            break;
        }
    pthread_mutex_unlock(&images_lock);
    ((PFN_vkDestroyImage)next_gdpa(device, "vkDestroyImage"))(device, image, alloc);
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateImageView(VkDevice device, const VkImageViewCreateInfo *info, const VkAllocationCallbacks *alloc,
                      VkImageView *view) {
    PFN_vkCreateImageView next = (PFN_vkCreateImageView)next_gdpa(device, "vkCreateImageView");
    const VkImageSubresourceRange *r = &info->subresourceRange;
    VkImageViewCreateInfo patched = *info;
    int padded = 0;
    pthread_mutex_lock(&images_lock);
    for (size_t i = 0; i < n_images; i++)
        if (images[i].image == info->image) {
            /* The hidden level must stay hidden, so its images never keep the sentinel. */
            padded = images[i].padded;
            if (!padded && !enabled("VIV_NO_MIP_FIX")) break;
            if (r->levelCount == VK_REMAINING_MIP_LEVELS && images[i].mip_levels > r->baseMipLevel)
                patched.subresourceRange.levelCount = images[i].mip_levels - r->baseMipLevel;
            if (r->layerCount == VK_REMAINING_ARRAY_LAYERS && images[i].array_layers > r->baseArrayLayer)
                patched.subresourceRange.layerCount = images[i].array_layers - r->baseArrayLayer;
            break;
        }
    pthread_mutex_unlock(&images_lock);
    VkResult res = next(device, &patched, alloc, view);
    if (res != VK_SUCCESS) return res;
    VkImageView twin = VK_NULL_HANDLE;
    if (padded && patched.subresourceRange.baseMipLevel == 0) {
        VkImageViewCreateInfo two = patched;
        two.subresourceRange.levelCount = 2;
        if (next(device, &two, NULL, &twin) != VK_SUCCESS) twin = VK_NULL_HANDLE;
    }
    pthread_mutex_lock(&hmap_lock);
    int stored = twin && hmap_put(&twin_views, H(*view), H(twin), 0);
    if (!stored) hmap_del(&twin_views, H(*view)); /* a handle the driver handed out again */
    pthread_mutex_unlock(&hmap_lock);
    if (twin && !stored) ((PFN_vkDestroyImageView)next_gdpa(device, "vkDestroyImageView"))(device, twin, NULL);
    return res;
}

static VKAPI_ATTR void VKAPI_CALL
layer_DestroyImageView(VkDevice device, VkImageView view, const VkAllocationCallbacks *alloc) {
    PFN_vkDestroyImageView next = (PFN_vkDestroyImageView)next_gdpa(device, "vkDestroyImageView");
    uint64_t twin = 0;
    pthread_mutex_lock(&hmap_lock);
    if (hmap_get(&twin_views, H(view), &twin, NULL)) hmap_del(&twin_views, H(view));
    pthread_mutex_unlock(&hmap_lock);
    if (twin) next(device, (VkImageView)(uintptr_t)twin, NULL);
    next(device, view, alloc);
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateSampler(VkDevice device, const VkSamplerCreateInfo *info, const VkAllocationCallbacks *alloc, VkSampler *sampler) {
    VkResult r = ((PFN_vkCreateSampler)next_gdpa(device, "vkCreateSampler"))(device, info, alloc, sampler);
    if (r != VK_SUCCESS) return r;
    VkSamplerCreateInfo *keep = NULL;
    /* A nearest mip filter stays on level 0 up to a LOD of 0.5; a linear one blends level 1 in
     * from any LOD above 0. */
    int leaves_level0 = info->maxLod > 0.25f || (info->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR && info->maxLod > 0.0f);
    if (!info->pNext && leaves_level0 && enabled("VIV_NO_VS_TS_FIX") && (keep = malloc(sizeof *keep))) {
        /* Level 0 only, but still minFilter when minified: a maxLod of 0 would make every read a
         * magnification. With the nearest level and a LOD of at most 0.25 that level is always 0. */
        *keep = *info;
        keep->mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        keep->maxLod = keep->maxLod > 0.25f ? 0.25f : keep->maxLod;
        keep->minLod = keep->minLod > keep->maxLod ? keep->maxLod : keep->minLod;
    }
    pthread_mutex_lock(&hmap_lock);
    int stored = keep && hmap_put(&lod_samplers, H(*sampler), 0, H(keep));
    if (!stored) hmap_del(&lod_samplers, H(*sampler)); /* a handle the driver handed out again */
    pthread_mutex_unlock(&hmap_lock);
    if (!stored) free(keep);
    return r;
}

static VKAPI_ATTR void VKAPI_CALL
layer_DestroySampler(VkDevice device, VkSampler sampler, const VkAllocationCallbacks *alloc) {
    PFN_vkDestroySampler next = (PFN_vkDestroySampler)next_gdpa(device, "vkDestroySampler");
    uint64_t twin = 0, keep = 0;
    pthread_mutex_lock(&hmap_lock);
    if (hmap_get(&lod_samplers, H(sampler), &twin, &keep)) hmap_del(&lod_samplers, H(sampler));
    pthread_mutex_unlock(&hmap_lock);
    if (twin) next(device, (VkSampler)(uintptr_t)twin, NULL);
    free((void *)(uintptr_t)keep);
    next(device, sampler, alloc);
}

/* The level-0-only twin of a sampler, or the sampler itself if it has none. */
static VkSampler level0_sampler(VkDevice device, VkSampler sampler) {
    uint64_t twin = 0, keep = 0;
    pthread_mutex_lock(&hmap_lock);
    if (hmap_get(&lod_samplers, H(sampler), &twin, &keep) && !twin) {
        VkSampler made;
        if (((PFN_vkCreateSampler)next_gdpa(device, "vkCreateSampler"))(device, (void *)(uintptr_t)keep, NULL, &made) == VK_SUCCESS) {
            if (hmap_put(&lod_samplers, H(sampler), H(made), keep)) twin = H(made);
            else ((PFN_vkDestroySampler)next_gdpa(device, "vkDestroySampler"))(device, made, NULL);
        }
    }
    pthread_mutex_unlock(&hmap_lock);
    return twin ? (VkSampler)(uintptr_t)twin : sampler;
}

static int is_image_descriptor(VkDescriptorType t) {
    return t == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || t == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
}

/* Stage flags of one binding of a set layout, 0 if unknown. */
static VkShaderStageFlags binding_stages(VkDescriptorSetLayout layout, uint32_t binding, int *any_vertex_image) {
    VkShaderStageFlags found = 0;
    pthread_mutex_lock(&layouts_lock);
    for (size_t i = 0; i < n_sets; i++) {
        if (sets[i].layout != layout) continue;
        for (uint32_t k = 0; k < sets[i].n; k++) {
            const VkDescriptorSetLayoutBinding *b = &sets[i].bindings[k];
            if (!is_image_descriptor(b->descriptorType) || !(b->stageFlags & VK_SHADER_STAGE_VERTEX_BIT)) continue;
            if (any_vertex_image) *any_vertex_image = 1;
            if (b->binding == binding) found = b->stageFlags;
        }
        break;
    }
    pthread_mutex_unlock(&layouts_lock);
    return found;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_AllocateDescriptorSets(VkDevice device, const VkDescriptorSetAllocateInfo *info, VkDescriptorSet *out) {
    VkResult r = ((PFN_vkAllocateDescriptorSets)next_gdpa(device, "vkAllocateDescriptorSets"))(device, info, out);
    if (r != VK_SUCCESS || !enabled("VIV_NO_VS_TS_FIX")) return r;
    for (uint32_t i = 0; i < info->descriptorSetCount; i++) {
        int vertex_image = 0;
        binding_stages(info->pSetLayouts[i], UINT32_MAX, &vertex_image);
        pthread_mutex_lock(&hmap_lock);
        if (vertex_image) hmap_put(&vs_sets, H(out[i]), H(info->pSetLayouts[i]), H(info->descriptorPool));
        else hmap_del(&vs_sets, H(out[i])); /* a handle the driver handed out again */
        pthread_mutex_unlock(&hmap_lock);
    }
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_FreeDescriptorSets(VkDevice device, VkDescriptorPool pool, uint32_t n, const VkDescriptorSet *list) {
    pthread_mutex_lock(&hmap_lock);
    for (uint32_t i = 0; i < n; i++) hmap_del(&vs_sets, H(list[i]));
    pthread_mutex_unlock(&hmap_lock);
    return ((PFN_vkFreeDescriptorSets)next_gdpa(device, "vkFreeDescriptorSets"))(device, pool, n, list);
}

static void forget_pool_sets(VkDescriptorPool pool) {
    pthread_mutex_lock(&hmap_lock);
    for (size_t i = 0; i < vs_sets.cap; i++)
        if (vs_sets.e[i].k && vs_sets.e[i].k != HMAP_TOMB && vs_sets.e[i].b == H(pool)) vs_sets.e[i].k = HMAP_TOMB;
    pthread_mutex_unlock(&hmap_lock);
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_ResetDescriptorPool(VkDevice device, VkDescriptorPool pool, VkDescriptorPoolResetFlags flags) {
    forget_pool_sets(pool);
    return ((PFN_vkResetDescriptorPool)next_gdpa(device, "vkResetDescriptorPool"))(device, pool, flags);
}

static VKAPI_ATTR void VKAPI_CALL
layer_DestroyDescriptorPool(VkDevice device, VkDescriptorPool pool, const VkAllocationCallbacks *alloc) {
    forget_pool_sets(pool);
    ((PFN_vkDestroyDescriptorPool)next_gdpa(device, "vkDestroyDescriptorPool"))(device, pool, alloc);
}

static VKAPI_ATTR void VKAPI_CALL
layer_UpdateDescriptorSets(VkDevice device, uint32_t n_writes, const VkWriteDescriptorSet *writes, uint32_t n_copies,
                           const VkCopyDescriptorSet *copies) {
    PFN_vkUpdateDescriptorSets next = (PFN_vkUpdateDescriptorSets)next_gdpa(device, "vkUpdateDescriptorSets");
    VkWriteDescriptorSet *patched = NULL;
    VkDescriptorImageInfo **owned = NULL;
    for (uint32_t i = 0; i < n_writes; i++) {
        const VkWriteDescriptorSet *w = &writes[i];
        if (!is_image_descriptor(w->descriptorType) || !w->pImageInfo) continue;
        uint64_t layout = 0;
        pthread_mutex_lock(&hmap_lock);
        int tracked = hmap_get(&vs_sets, H(w->dstSet), &layout, NULL);
        pthread_mutex_unlock(&hmap_lock);
        if (!tracked ||
            !(binding_stages((VkDescriptorSetLayout)(uintptr_t)layout, w->dstBinding, NULL) & VK_SHADER_STAGE_VERTEX_BIT))
            continue;
        VkDescriptorImageInfo *copy = NULL;
        for (uint32_t k = 0; k < w->descriptorCount; k++) {
            uint64_t twin = 0;
            pthread_mutex_lock(&hmap_lock);
            int has = hmap_get(&twin_views, H(w->pImageInfo[k].imageView), &twin, NULL);
            pthread_mutex_unlock(&hmap_lock);
            if (!has) continue;
            if (!copy) {
                if (!(copy = malloc(w->descriptorCount * sizeof *copy))) break;
                memcpy(copy, w->pImageInfo, w->descriptorCount * sizeof *copy);
            }
            copy[k].imageView = (VkImageView)(uintptr_t)twin;
            if (w->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && copy[k].sampler)
                copy[k].sampler = level0_sampler(device, copy[k].sampler);
            unsigned long n = __atomic_add_fetch(&n_twin_writes, 1, __ATOMIC_RELAXED);
            if (!(n & (n - 1)) && debug())
                fprintf(stderr, "viv_spv_inline: %lu vertex-visible descriptor(s) given a two-level view\n", n);
        }
        if (!copy) continue;
        if (!patched) {
            patched = malloc(n_writes * sizeof *patched);
            owned = calloc(n_writes, sizeof *owned);
            if (!patched || !owned) {
                free(copy);
                break;
            }
            memcpy(patched, writes, n_writes * sizeof *patched);
        }
        patched[i].pImageInfo = owned[i] = copy;
    }
    next(device, n_writes, patched && owned ? patched : writes, n_copies, copies);
    for (uint32_t i = 0; owned && i < n_writes; i++) free(owned[i]);
    free(owned);
    free(patched);
}

static PFN_vkVoidFunction next_instance_fn(const char *core, const char *khr) {
    PFN_vkVoidFunction f = next_gipa(g_instance, core);
    return f ? f : next_gipa(g_instance, khr);
}

static int fake_sampled_depth(VkFormat f) {
    if (f == VK_FORMAT_D24_UNORM_S8_UINT)
        return enabled("VIV_NO_D24S8_SAMPLED");
    if (f == VK_FORMAT_X8_D24_UNORM_PACK32)
        return enabled("VIV_NO_X8D24_SAMPLED");
    return 0;
}

static void fake_d24s8(VkFormat f, VkFormatProperties *p) {
    if (fake_sampled_depth(f) && (p->optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT))
        p->optimalTilingFeatures |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
}

static VKAPI_ATTR void VKAPI_CALL
layer_GetPhysicalDeviceFormatProperties(VkPhysicalDevice pd, VkFormat f, VkFormatProperties *p) {
    ((PFN_vkGetPhysicalDeviceFormatProperties)next_gipa(g_instance, "vkGetPhysicalDeviceFormatProperties"))(pd, f, p);
    fake_d24s8(f, p);
}

static VKAPI_ATTR void VKAPI_CALL
layer_GetPhysicalDeviceFormatProperties2(VkPhysicalDevice pd, VkFormat f, VkFormatProperties2 *p) {
    ((PFN_vkGetPhysicalDeviceFormatProperties2)
     next_instance_fn("vkGetPhysicalDeviceFormatProperties2",
                      "vkGetPhysicalDeviceFormatProperties2KHR"))(pd, f, p);
    fake_d24s8(f, &p->formatProperties);
}

/* Skia draws small paths into a 4x R8 mask image, and on this driver the mask comes out empty and
 * pieces of it land in other images. It asks here which sample counts a format has and picks other
 * path renderers when 4x is missing, so do not offer it for R8 color attachments. Images that are
 * made at 4x without asking are left alone. Rastering then costs what it does under GLES. */
static void hide_r8_msaa(VkFormat f, VkImageUsageFlags u, VkImageFormatProperties *p) {
    if (f == VK_FORMAT_R8_UNORM && (u & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) && enabled("VIV_NO_R8_MSAA_FIX"))
        p->sampleCounts = VK_SAMPLE_COUNT_1_BIT;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_GetPhysicalDeviceImageFormatProperties(VkPhysicalDevice pd, VkFormat f, VkImageType t, VkImageTiling tl,
                                             VkImageUsageFlags u, VkImageCreateFlags fl, VkImageFormatProperties *p) {
    PFN_vkGetPhysicalDeviceImageFormatProperties next =
        (PFN_vkGetPhysicalDeviceImageFormatProperties)next_gipa(g_instance, "vkGetPhysicalDeviceImageFormatProperties");
    VkResult r = next(pd, f, t, tl, u, fl, p);
    if (r == VK_ERROR_FORMAT_NOT_SUPPORTED && fake_sampled_depth(f) && (u & VK_IMAGE_USAGE_SAMPLED_BIT))
        r = next(pd, f, t, tl, u & ~VK_IMAGE_USAGE_SAMPLED_BIT, fl, p);
    if (r == VK_SUCCESS) hide_r8_msaa(f, u, p);
    return r;
}

static void fix_handle_types(VkExternalMemoryProperties *m, VkExternalMemoryHandleTypeFlags asked) {
    if (m->externalMemoryFeatures && enabled("VIV_NO_HANDLE_FIX")) m->compatibleHandleTypes |= asked;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_GetPhysicalDeviceImageFormatProperties2(VkPhysicalDevice pd, const VkPhysicalDeviceImageFormatInfo2 *info,
                                              VkImageFormatProperties2 *p) {
    VkResult r = ((PFN_vkGetPhysicalDeviceImageFormatProperties2)
                  next_instance_fn("vkGetPhysicalDeviceImageFormatProperties2",
                                   "vkGetPhysicalDeviceImageFormatProperties2KHR"))(pd, info, p);
    if (r != VK_SUCCESS) return r;
    hide_r8_msaa(info->format, info->usage, &p->imageFormatProperties);
    const VkPhysicalDeviceExternalImageFormatInfo *in = info->pNext;
    while (in && in->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO) in = in->pNext;
    VkExternalImageFormatProperties *out = p->pNext;
    while (out && out->sType != VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES) out = out->pNext;
    if (in && out) fix_handle_types(&out->externalMemoryProperties, in->handleType);
    return r;
}

static VKAPI_ATTR void VKAPI_CALL
layer_GetPhysicalDeviceExternalBufferProperties(VkPhysicalDevice pd, const VkPhysicalDeviceExternalBufferInfo *info,
                                                VkExternalBufferProperties *p) {
    ((PFN_vkGetPhysicalDeviceExternalBufferProperties)
     next_instance_fn("vkGetPhysicalDeviceExternalBufferProperties",
                      "vkGetPhysicalDeviceExternalBufferPropertiesKHR"))(pd, info, p);
    fix_handle_types(&p->externalMemoryProperties, info->handleType);
}

static const uint32_t clear_vs[] = {
    0x07230203, 0x00010000, 0x00070000, 0x0000001c, 0x00000000, 0x00020011, 0x00000001, 0x0003000e,
    0x00000000, 0x00000001, 0x0007000f, 0x00000000, 0x00000001, 0x6e69616d, 0x00000000, 0x00000002,
    0x00000003, 0x00040047, 0x00000002, 0x0000000b, 0x0000002a, 0x00040047, 0x00000003, 0x0000000b,
    0x00000000, 0x00020013, 0x00000004, 0x00030021, 0x00000005, 0x00000004, 0x00040015, 0x00000006,
    0x00000020, 0x00000001, 0x00030016, 0x00000007, 0x00000020, 0x00040017, 0x00000008, 0x00000007,
    0x00000004, 0x00040020, 0x00000009, 0x00000001, 0x00000006, 0x00040020, 0x0000000a, 0x00000003,
    0x00000008, 0x0004003b, 0x00000009, 0x00000002, 0x00000001, 0x0004003b, 0x0000000a, 0x00000003,
    0x00000003, 0x0004002b, 0x00000006, 0x0000000b, 0x00000001, 0x0004002b, 0x00000006, 0x0000000c,
    0x00000002, 0x0004002b, 0x00000007, 0x0000000d, 0x00000000, 0x0004002b, 0x00000007, 0x0000000e,
    0x3f800000, 0x0004002b, 0x00000007, 0x0000000f, 0x40000000, 0x00050036, 0x00000004, 0x00000001,
    0x00000000, 0x00000005, 0x000200f8, 0x00000010, 0x0004003d, 0x00000006, 0x00000011, 0x00000002,
    0x000500c4, 0x00000006, 0x00000012, 0x00000011, 0x0000000b, 0x000500c7, 0x00000006, 0x00000013,
    0x00000012, 0x0000000c, 0x000500c7, 0x00000006, 0x00000014, 0x00000011, 0x0000000c, 0x0004006f,
    0x00000007, 0x00000015, 0x00000013, 0x0004006f, 0x00000007, 0x00000016, 0x00000014, 0x00050085,
    0x00000007, 0x00000017, 0x00000015, 0x0000000f, 0x00050083, 0x00000007, 0x00000018, 0x00000017,
    0x0000000e, 0x00050085, 0x00000007, 0x00000019, 0x00000016, 0x0000000f, 0x00050083, 0x00000007,
    0x0000001a, 0x00000019, 0x0000000e, 0x00070050, 0x00000008, 0x0000001b, 0x00000018, 0x0000001a,
    0x0000000d, 0x0000000e, 0x0003003e, 0x00000003, 0x0000001b, 0x000100fd, 0x00010038,
};

static const uint32_t clear_fs[] = {
    0x07230203, 0x00010000, 0x00070000, 0x0000000b, 0x00000000, 0x00020011, 0x00000001, 0x0003000e,
    0x00000000, 0x00000001, 0x0006000f, 0x00000004, 0x00000001, 0x6e69616d, 0x00000000, 0x00000002,
    0x00030010, 0x00000001, 0x00000007, 0x00040047, 0x00000002, 0x0000001e, 0x00000000, 0x00020013,
    0x00000003, 0x00030021, 0x00000004, 0x00000003, 0x00030016, 0x00000005, 0x00000020, 0x00040017,
    0x00000006, 0x00000005, 0x00000004, 0x00040020, 0x00000007, 0x00000003, 0x00000006, 0x0004003b,
    0x00000007, 0x00000002, 0x00000003, 0x0004002b, 0x00000005, 0x00000008, 0x3f800000, 0x0007002c,
    0x00000006, 0x00000009, 0x00000008, 0x00000008, 0x00000008, 0x00000008, 0x00050036, 0x00000003,
    0x00000001, 0x00000000, 0x00000004, 0x000200f8, 0x0000000a, 0x0003003e, 0x00000002, 0x00000009,
    0x000100fd, 0x00010038,
};

#define NEXT(fn) ({ static PFN_##fn f_; if (!f_) f_ = (PFN_##fn)next_gdpa(g_device, #fn); f_; })
#define NEXT_KHR(fn) ({ \
    static PFN_##fn f_; \
    if (!f_) f_ = (PFN_##fn)next_gdpa(g_device, #fn); \
    if (!f_) f_ = (PFN_##fn)next_gdpa(g_device, #fn "KHR"); \
    f_; \
})

struct subpass_info {
    VkSampleCountFlagBits samples;
    uint8_t drawable, has_ds;
};

struct pass_info {
    struct pass_info *next;
    VkRenderPass pass;
    uint32_t n;
    VkPipeline *pipelines;
    struct subpass_info *sub;
};

struct fb_info {
    struct fb_info *next;
    VkFramebuffer fb;
    uint32_t w, h;
};

struct cmd_state {
    struct cmd_state *next;
    VkCommandBuffer cmd;
    VkCommandPool pool;
    struct pass_info *pass;
    uint32_t subpass, w, h, have, queries;
    int secondary;
    VkPipeline pipeline;
    int size_query, compute_size_query;
    VkViewport viewport;
    VkRect2D scissor;
    float blend[4], bias[3], line_width, bounds[2];
    uint32_t stencil_ref[2], stencil_cmp[2], stencil_wr[2];
};

static pthread_mutex_t clear_lock = PTHREAD_MUTEX_INITIALIZER;
static struct pass_info *passes;
static struct fb_info *fbs;
#define CMD_BUCKETS 256
static struct cmd_state *cmds[CMD_BUCKETS];
static VkShaderModule clear_vs_module, clear_fs_module;
static VkPipelineLayout clear_layout;

static int clear_format_ok(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R5G6B5_UNORM_PACK16: case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32: case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32: case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        return 1;
    default:
        return 0;
    }
}

static struct cmd_state **cmd_bucket(VkCommandBuffer cmd) {
    return &cmds[((uintptr_t)cmd >> 4) % CMD_BUCKETS];
}

static struct cmd_state *cmd_state(VkCommandBuffer cmd) {
    pthread_mutex_lock(&clear_lock);
    struct cmd_state **b = cmd_bucket(cmd), *s = *b;
    while (s && s->cmd != cmd) s = s->next;
    if (!s && (s = calloc(1, sizeof *s))) {
        s->cmd = cmd;
        s->next = *b;
        *b = s;
    }
    pthread_mutex_unlock(&clear_lock);
    return s;
}

static void forget_cmds(VkCommandBuffer cmd, VkCommandPool pool, struct pass_info *pass) {
    for (uint32_t i = 0; i < CMD_BUCKETS; i++) {
        for (struct cmd_state **s = &cmds[i]; *s;) {
            struct cmd_state *dead = *s;
            if (pass && dead->pass == pass) dead->pass = NULL;
            if (pass || (cmd && dead->cmd != cmd) || (pool && dead->pool != pool)) { s = &dead->next; continue; }
            *s = dead->next;
            free(dead);
        }
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_AllocateCommandBuffers(VkDevice device, const VkCommandBufferAllocateInfo *info, VkCommandBuffer *list) {
    VkResult r = NEXT(vkAllocateCommandBuffers)(device, info, list);
    for (uint32_t i = 0; r == VK_SUCCESS && i < info->commandBufferCount; i++) {
        struct cmd_state *s = cmd_state(list[i]);
        if (s) {
            s->pool = info->commandPool;
            s->secondary = info->level == VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        }
    }
    return r;
}

static VKAPI_ATTR void VKAPI_CALL
layer_FreeCommandBuffers(VkDevice device, VkCommandPool pool, uint32_t n, const VkCommandBuffer *list) {
    pthread_mutex_lock(&clear_lock);
    for (uint32_t i = 0; i < n; i++)
        if (list[i]) forget_cmds(list[i], VK_NULL_HANDLE, NULL);
    pthread_mutex_unlock(&clear_lock);
    NEXT(vkFreeCommandBuffers)(device, pool, n, list);
}

static VKAPI_ATTR void VKAPI_CALL
layer_DestroyCommandPool(VkDevice device, VkCommandPool pool, const VkAllocationCallbacks *alloc) {
    pthread_mutex_lock(&clear_lock);
    if (pool) forget_cmds(NULL, pool, NULL);
    pthread_mutex_unlock(&clear_lock);
    NEXT(vkDestroyCommandPool)(device, pool, alloc);
}

static VKAPI_ATTR void VKAPI_CALL
layer_DestroyPipeline(VkDevice device, VkPipeline pipeline, const VkAllocationCallbacks *alloc) {
    if (pipeline) forget_pipelines(pipeline);
    NEXT(vkDestroyPipeline)(device, pipeline, alloc);
}

static void add_pass(VkRenderPass pass, uint32_t n, struct subpass_info *sub) {
    struct pass_info *p = calloc(1, sizeof *p);
    VkPipeline *pipelines = calloc(n ? n : 1, sizeof *pipelines);
    if (!p || !pipelines || !sub) { free(p); free(pipelines); free(sub); return; }
    p->pass = pass; p->n = n; p->sub = sub; p->pipelines = pipelines;
    pthread_mutex_lock(&clear_lock);
    p->next = passes;
    passes = p;
    pthread_mutex_unlock(&clear_lock);
}

static int pass_has_ds(VkRenderPass pass, uint32_t subpass) {
    int has_ds = 0;
    pthread_mutex_lock(&clear_lock);
    for (struct pass_info *p = passes; p; p = p->next)
        if (p->pass == pass) {
            has_ds = subpass < p->n && p->sub[subpass].has_ds;
            break;
        }
    pthread_mutex_unlock(&clear_lock);
    return has_ds;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateRenderPass(VkDevice device, const VkRenderPassCreateInfo *info, const VkAllocationCallbacks *alloc, VkRenderPass *pass) {
    VkResult r = NEXT(vkCreateRenderPass)(device, info, alloc, pass);
    if (r != VK_SUCCESS) return r;
    struct subpass_info *sub = calloc(info->subpassCount ? info->subpassCount : 1, sizeof *sub);
    for (uint32_t i = 0; sub && i < info->subpassCount; i++) {
        const VkSubpassDescription *d = &info->pSubpasses[i];
        uint32_t a = d->colorAttachmentCount == 1 ? d->pColorAttachments[0].attachment : VK_ATTACHMENT_UNUSED;
        sub[i].has_ds = d->pDepthStencilAttachment && d->pDepthStencilAttachment->attachment != VK_ATTACHMENT_UNUSED;
        if (a >= info->attachmentCount) continue;
        sub[i].samples = info->pAttachments[a].samples;
        sub[i].drawable = clear_format_ok(info->pAttachments[a].format);
    }
    add_pass(*pass, info->subpassCount, sub);
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateRenderPass2(VkDevice device, const VkRenderPassCreateInfo2 *info, const VkAllocationCallbacks *alloc, VkRenderPass *pass) {
    VkResult r = NEXT_KHR(vkCreateRenderPass2)(device, info, alloc, pass);
    if (r != VK_SUCCESS) return r;
    struct subpass_info *sub = calloc(info->subpassCount ? info->subpassCount : 1, sizeof *sub);
    for (uint32_t i = 0; sub && i < info->subpassCount; i++) {
        const VkSubpassDescription2 *d = &info->pSubpasses[i];
        uint32_t a = d->colorAttachmentCount == 1 ? d->pColorAttachments[0].attachment : VK_ATTACHMENT_UNUSED;
        sub[i].has_ds = d->pDepthStencilAttachment && d->pDepthStencilAttachment->attachment != VK_ATTACHMENT_UNUSED;
        if (a >= info->attachmentCount || d->viewMask) continue;
        sub[i].samples = info->pAttachments[a].samples;
        sub[i].drawable = clear_format_ok(info->pAttachments[a].format);
    }
    add_pass(*pass, info->subpassCount, sub);
    return r;
}

static void free_pass(VkDevice device, struct pass_info *p) {
    for (uint32_t i = 0; i < p->n; i++)
        if (p->pipelines[i]) NEXT(vkDestroyPipeline)(device, p->pipelines[i], NULL);
    free(p->pipelines);
    free(p->sub);
    free(p);
}

static VKAPI_ATTR void VKAPI_CALL
layer_DestroyRenderPass(VkDevice device, VkRenderPass pass, const VkAllocationCallbacks *alloc) {
    pthread_mutex_lock(&clear_lock);
    struct pass_info *found = NULL;
    for (struct pass_info **p = &passes; *p; p = &(*p)->next)
        if ((*p)->pass == pass) { found = *p; *p = found->next; break; }
    if (found) forget_cmds(NULL, VK_NULL_HANDLE, found);
    pthread_mutex_unlock(&clear_lock);
    if (found) free_pass(device, found);
    NEXT(vkDestroyRenderPass)(device, pass, alloc);
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateFramebuffer(VkDevice device, const VkFramebufferCreateInfo *info, const VkAllocationCallbacks *alloc, VkFramebuffer *fb) {
    VkResult r = NEXT(vkCreateFramebuffer)(device, info, alloc, fb);
    struct fb_info *f = r == VK_SUCCESS ? calloc(1, sizeof *f) : NULL;
    if (f) {
        f->fb = *fb; f->w = info->width; f->h = info->height;
        pthread_mutex_lock(&clear_lock);
        f->next = fbs;
        fbs = f;
        pthread_mutex_unlock(&clear_lock);
    }
    return r;
}

static VKAPI_ATTR void VKAPI_CALL
layer_DestroyFramebuffer(VkDevice device, VkFramebuffer fb, const VkAllocationCallbacks *alloc) {
    pthread_mutex_lock(&clear_lock);
    for (struct fb_info **f = &fbs; *f; f = &(*f)->next)
        if ((*f)->fb == fb) { struct fb_info *dead = *f; *f = dead->next; free(dead); break; }
    pthread_mutex_unlock(&clear_lock);
    NEXT(vkDestroyFramebuffer)(device, fb, alloc);
}

static VKAPI_ATTR void VKAPI_CALL
layer_DestroyDevice(VkDevice device, const VkAllocationCallbacks *alloc) {
    PFN_vkDestroyDevice destroy = (PFN_vkDestroyDevice)next_gdpa(device, "vkDestroyDevice");
    pthread_mutex_lock(&clear_lock);
    struct pass_info *p = passes;
    passes = NULL;
    forget_cmds(NULL, VK_NULL_HANDLE, NULL);
    while (fbs) { struct fb_info *n = fbs->next; free(fbs); fbs = n; }
    pthread_mutex_unlock(&clear_lock);
    forget_pipelines(VK_NULL_HANDLE);
    while (p) { struct pass_info *n = p->next; free_pass(device, p); p = n; }
    if (clear_vs_module) NEXT(vkDestroyShaderModule)(device, clear_vs_module, NULL);
    if (clear_fs_module) NEXT(vkDestroyShaderModule)(device, clear_fs_module, NULL);
    if (clear_layout) NEXT(vkDestroyPipelineLayout)(device, clear_layout, NULL);
    clear_vs_module = clear_fs_module = VK_NULL_HANDLE;
    clear_layout = VK_NULL_HANDLE;
    destroy(device, alloc);
}

static VkPipeline clear_pipeline(struct pass_info *p, uint32_t subpass) {
    pthread_mutex_lock(&clear_lock);
    VkPipeline pipeline = p->pipelines[subpass];
    if (pipeline) goto out;
    if (!clear_layout) {
        VkShaderModuleCreateInfo vs = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof clear_vs, clear_vs };
        VkShaderModuleCreateInfo fs = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof clear_fs, clear_fs };
        VkPipelineLayoutCreateInfo pl = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        VkShaderModule vsm = VK_NULL_HANDLE, fsm = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        int have_vs = NEXT(vkCreateShaderModule)(g_device, &vs, NULL, &vsm) == VK_SUCCESS;
        int have_fs = have_vs && NEXT(vkCreateShaderModule)(g_device, &fs, NULL, &fsm) == VK_SUCCESS;
        if (!have_fs || NEXT(vkCreatePipelineLayout)(g_device, &pl, NULL, &layout) != VK_SUCCESS) {
            if (have_fs) NEXT(vkDestroyShaderModule)(g_device, fsm, NULL);
            if (have_vs) NEXT(vkDestroyShaderModule)(g_device, vsm, NULL);
            goto out;
        }
        clear_vs_module = vsm;
        clear_fs_module = fsm;
        clear_layout = layout;
    }
    VkPipelineShaderStageCreateInfo stages[2] = {
        { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_VERTEX_BIT, clear_vs_module, "main", NULL },
        { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_FRAGMENT_BIT, clear_fs_module, "main", NULL },
    };
    VkPipelineVertexInputStateCreateInfo vi = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineInputAssemblyStateCreateInfo ia = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0,
                                                  VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE };
    VkPipelineViewportStateCreateInfo vp = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, NULL, 0, 1, NULL, 1, NULL };
    VkPipelineRasterizationStateCreateInfo rs = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
    ms.rasterizationSamples = p->sub[subpass].samples;
    VkPipelineDepthStencilStateCreateInfo ds = { VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
    VkPipelineColorBlendAttachmentState att = { VK_TRUE, VK_BLEND_FACTOR_CONSTANT_COLOR, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
                                                VK_BLEND_FACTOR_CONSTANT_ALPHA, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 0xf };
    VkPipelineColorBlendStateCreateInfo cb = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
    cb.attachmentCount = 1;
    cb.pAttachments = &att;
    VkDynamicState dyn[3] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_BLEND_CONSTANTS };
    VkPipelineDynamicStateCreateInfo dy = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, 3, dyn };
    VkGraphicsPipelineCreateInfo info = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
    info.stageCount = 2;
    info.pStages = stages;
    info.pVertexInputState = &vi;
    info.pInputAssemblyState = &ia;
    info.pViewportState = &vp;
    info.pRasterizationState = &rs;
    info.pMultisampleState = &ms;
    info.pDepthStencilState = p->sub[subpass].has_ds ? &ds : NULL;
    info.pColorBlendState = &cb;
    info.pDynamicState = &dy;
    info.layout = clear_layout;
    info.renderPass = p->pass;
    info.subpass = subpass;
    if (NEXT(vkCreateGraphicsPipelines)(g_device, VK_NULL_HANDLE, 1, &info, NULL, &pipeline) != VK_SUCCESS)
        pipeline = VK_NULL_HANDLE;
    p->pipelines[subpass] = pipeline;
out:
    pthread_mutex_unlock(&clear_lock);
    return pipeline;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_BeginCommandBuffer(VkCommandBuffer cmd, const VkCommandBufferBeginInfo *info) {
    struct cmd_state *s = cmd_state(cmd);
    if (s) {
        const VkCommandBufferInheritanceInfo *in = s->secondary ? info->pInheritanceInfo : NULL;
        s->pass = NULL;
        s->have = 0;
        s->pipeline = VK_NULL_HANDLE;
        s->queries = in && (in->occlusionQueryEnable || in->pipelineStatistics);
    }
    return NEXT(vkBeginCommandBuffer)(cmd, info);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdBeginQuery(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query, VkQueryControlFlags flags) {
    struct cmd_state *s = cmd_state(cmd);
    if (s) s->queries++;
    NEXT(vkCmdBeginQuery)(cmd, pool, query, flags);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdEndQuery(VkCommandBuffer cmd, VkQueryPool pool, uint32_t query) {
    struct cmd_state *s = cmd_state(cmd);
    if (s && s->queries) s->queries--;
    NEXT(vkCmdEndQuery)(cmd, pool, query);
}

static void begin_pass(VkCommandBuffer cmd, const VkRenderPassBeginInfo *info) {
    struct cmd_state *s = cmd_state(cmd);
    if (!s) return;
    pthread_mutex_lock(&clear_lock);
    struct pass_info *p = passes;
    while (p && p->pass != info->renderPass) p = p->next;
    struct fb_info *f = fbs;
    while (f && f->fb != info->framebuffer) f = f->next;
    s->pass = f ? p : NULL;
    s->subpass = 0;
    if (f) { s->w = f->w; s->h = f->h; }
    pthread_mutex_unlock(&clear_lock);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdBeginRenderPass(VkCommandBuffer cmd, const VkRenderPassBeginInfo *info, VkSubpassContents contents) {
    begin_pass(cmd, info);
    NEXT(vkCmdBeginRenderPass)(cmd, info, contents);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdBeginRenderPass2(VkCommandBuffer cmd, const VkRenderPassBeginInfo *info, const VkSubpassBeginInfo *begin) {
    begin_pass(cmd, info);
    NEXT_KHR(vkCmdBeginRenderPass2)(cmd, info, begin);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdNextSubpass(VkCommandBuffer cmd, VkSubpassContents contents) {
    struct cmd_state *s = cmd_state(cmd);
    if (s) s->subpass++;
    NEXT(vkCmdNextSubpass)(cmd, contents);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdNextSubpass2(VkCommandBuffer cmd, const VkSubpassBeginInfo *begin, const VkSubpassEndInfo *end) {
    struct cmd_state *s = cmd_state(cmd);
    if (s) s->subpass++;
    NEXT_KHR(vkCmdNextSubpass2)(cmd, begin, end);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdEndRenderPass(VkCommandBuffer cmd) {
    struct cmd_state *s = cmd_state(cmd);
    if (s) s->pass = NULL;
    NEXT(vkCmdEndRenderPass)(cmd);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdEndRenderPass2(VkCommandBuffer cmd, const VkSubpassEndInfo *end) {
    struct cmd_state *s = cmd_state(cmd);
    if (s) s->pass = NULL;
    NEXT_KHR(vkCmdEndRenderPass2)(cmd, end);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdExecuteCommands(VkCommandBuffer cmd, uint32_t n, const VkCommandBuffer *list) {
    struct cmd_state *s = cmd_state(cmd);
    if (s) { s->have = 0; s->pipeline = VK_NULL_HANDLE; }
    NEXT(vkCmdExecuteCommands)(cmd, n, list);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdBindPipeline(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline) {
    struct cmd_state *s = cmd_state(cmd);
    if (s && point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        s->pipeline = pipeline;
        s->size_query = any_size_query && pipeline_size_query(pipeline);
    }
    if (s && point == VK_PIPELINE_BIND_POINT_COMPUTE)
        s->compute_size_query = any_size_query && pipeline_size_query(pipeline);
    NEXT(vkCmdBindPipeline)(cmd, point, pipeline);
    if (!s || point != VK_PIPELINE_BIND_POINT_GRAPHICS || !(s->have & HAVE_STENCIL_REF) ||
        !(pipeline_dynamic(pipeline) & HAVE_STENCIL_REF) || !enabled("VIV_NO_STENCIL_REF_RESEND")) return;
    NEXT(vkCmdSetStencilReference)(cmd, VK_STENCIL_FACE_FRONT_BIT, s->stencil_ref[0]);
    NEXT(vkCmdSetStencilReference)(cmd, VK_STENCIL_FACE_BACK_BIT, s->stencil_ref[1]);
}

static int draw_begin(VkCommandBuffer cmd, int compute) {
    if (!vsc_value || !any_size_query) return -1;
    struct cmd_state *s = cmd_state(cmd);
    int size_query = s && (compute ? s->compute_size_query : s->size_query);
    compile_begin(size_query);
    return size_query;
}

static void draw_end(int size_query) {
    if (size_query >= 0) compile_end(size_query);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdDraw(VkCommandBuffer cmd, uint32_t vertices, uint32_t instances, uint32_t first_vertex, uint32_t first_instance) {
    int q = draw_begin(cmd, 0);
    NEXT(vkCmdDraw)(cmd, vertices, instances, first_vertex, first_instance);
    draw_end(q);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdDrawIndexed(VkCommandBuffer cmd, uint32_t indices, uint32_t instances, uint32_t first_index, int32_t vertex_offset,
                     uint32_t first_instance) {
    int q = draw_begin(cmd, 0);
    NEXT(vkCmdDrawIndexed)(cmd, indices, instances, first_index, vertex_offset, first_instance);
    draw_end(q);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdDrawIndirect(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, uint32_t count, uint32_t stride) {
    int q = draw_begin(cmd, 0);
    NEXT(vkCmdDrawIndirect)(cmd, buffer, offset, count, stride);
    draw_end(q);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdDrawIndexedIndirect(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, uint32_t count, uint32_t stride) {
    int q = draw_begin(cmd, 0);
    NEXT(vkCmdDrawIndexedIndirect)(cmd, buffer, offset, count, stride);
    draw_end(q);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdDispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z) {
    int q = draw_begin(cmd, 1);
    NEXT(vkCmdDispatch)(cmd, x, y, z);
    draw_end(q);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdDispatchIndirect(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset) {
    int q = draw_begin(cmd, 1);
    NEXT(vkCmdDispatchIndirect)(cmd, buffer, offset);
    draw_end(q);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdSetViewport(VkCommandBuffer cmd, uint32_t first, uint32_t n, const VkViewport *v) {
    struct cmd_state *s = cmd_state(cmd);
    if (s && first == 0 && n) { s->viewport = v[0]; s->have |= HAVE_VIEWPORT; }
    NEXT(vkCmdSetViewport)(cmd, first, n, v);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdSetScissor(VkCommandBuffer cmd, uint32_t first, uint32_t n, const VkRect2D *r) {
    struct cmd_state *s = cmd_state(cmd);
    if (s && first == 0 && n) { s->scissor = r[0]; s->have |= HAVE_SCISSOR; }
    NEXT(vkCmdSetScissor)(cmd, first, n, r);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdSetBlendConstants(VkCommandBuffer cmd, const float c[4]) {
    struct cmd_state *s = cmd_state(cmd);
    if (s) { memcpy(s->blend, c, sizeof s->blend); s->have |= HAVE_BLEND; }
    NEXT(vkCmdSetBlendConstants)(cmd, c);
}

static void set_faces(uint32_t v[2], VkStencilFaceFlags faces, uint32_t value) {
    if (faces & VK_STENCIL_FACE_FRONT_BIT) v[0] = value;
    if (faces & VK_STENCIL_FACE_BACK_BIT) v[1] = value;
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdSetStencilReference(VkCommandBuffer cmd, VkStencilFaceFlags faces, uint32_t v) {
    struct cmd_state *s = cmd_state(cmd);
    if (s) { set_faces(s->stencil_ref, faces, v); s->have |= HAVE_STENCIL_REF; }
    NEXT(vkCmdSetStencilReference)(cmd, faces, v);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdSetStencilCompareMask(VkCommandBuffer cmd, VkStencilFaceFlags faces, uint32_t v) {
    struct cmd_state *s = cmd_state(cmd);
    if (s) { set_faces(s->stencil_cmp, faces, v); s->have |= HAVE_STENCIL_CMP; }
    NEXT(vkCmdSetStencilCompareMask)(cmd, faces, v);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdSetStencilWriteMask(VkCommandBuffer cmd, VkStencilFaceFlags faces, uint32_t v) {
    struct cmd_state *s = cmd_state(cmd);
    if (s) { set_faces(s->stencil_wr, faces, v); s->have |= HAVE_STENCIL_WR; }
    NEXT(vkCmdSetStencilWriteMask)(cmd, faces, v);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdSetDepthBias(VkCommandBuffer cmd, float constant, float clamp, float slope) {
    struct cmd_state *s = cmd_state(cmd);
    if (s) { s->bias[0] = constant; s->bias[1] = clamp; s->bias[2] = slope; s->have |= HAVE_DEPTH_BIAS; }
    NEXT(vkCmdSetDepthBias)(cmd, constant, clamp, slope);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdSetLineWidth(VkCommandBuffer cmd, float w) {
    struct cmd_state *s = cmd_state(cmd);
    if (s) { s->line_width = w; s->have |= HAVE_LINE_WIDTH; }
    NEXT(vkCmdSetLineWidth)(cmd, w);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdSetDepthBounds(VkCommandBuffer cmd, float lo, float hi) {
    struct cmd_state *s = cmd_state(cmd);
    if (s) { s->bounds[0] = lo; s->bounds[1] = hi; s->have |= HAVE_DEPTH_BOUNDS; }
    NEXT(vkCmdSetDepthBounds)(cmd, lo, hi);
}

static VKAPI_ATTR void VKAPI_CALL
layer_CmdClearAttachments(VkCommandBuffer cmd, uint32_t na, const VkClearAttachment *att, uint32_t nr, const VkClearRect *rects) {
    struct cmd_state *s = enabled("VIV_NO_CLEAR_AS_DRAW") ? cmd_state(cmd) : NULL;
    int partial = 0;
    if (!s || s->queries || !s->pass || s->subpass >= s->pass->n || !s->pass->sub[s->subpass].drawable) goto driver;
    for (uint32_t i = 0; i < na; i++)
        if (att[i].aspectMask != VK_IMAGE_ASPECT_COLOR_BIT || att[i].colorAttachment != 0) goto driver;
    for (uint32_t i = 0; i < nr; i++) {
        const VkRect2D *r = &rects[i].rect;
        if (rects[i].baseArrayLayer != 0 || rects[i].layerCount != 1) goto driver;
        if (r->offset.x != 0 || r->offset.y != 0 || r->extent.width != s->w || r->extent.height != s->h) partial = 1;
    }
    VkPipeline pipeline = partial ? clear_pipeline(s->pass, s->subpass) : VK_NULL_HANDLE;
    if (!pipeline) goto driver;

    VkViewport viewport = { 0, 0, (float)s->w, (float)s->h, 0, 1 };
    NEXT(vkCmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    NEXT(vkCmdSetViewport)(cmd, 0, 1, &viewport);
    for (uint32_t i = 0; i < na; i++) {
        NEXT(vkCmdSetBlendConstants)(cmd, att[i].clearValue.color.float32);
        for (uint32_t k = 0; k < nr; k++) {
            NEXT(vkCmdSetScissor)(cmd, 0, 1, &rects[k].rect);
            NEXT(vkCmdDraw)(cmd, 3, 1, 0, 0);
        }
    }
    uint32_t have = s->have & (HAVE_VIEWPORT | HAVE_SCISSOR | HAVE_BLEND);
    if (s->pipeline) {
        NEXT(vkCmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->pipeline);
        have = s->have & pipeline_dynamic(s->pipeline);
    }
    if (have & HAVE_VIEWPORT) NEXT(vkCmdSetViewport)(cmd, 0, 1, &s->viewport);
    if (have & HAVE_SCISSOR) NEXT(vkCmdSetScissor)(cmd, 0, 1, &s->scissor);
    if (have & HAVE_BLEND) NEXT(vkCmdSetBlendConstants)(cmd, s->blend);
    for (int face = 0; face < 2; face++) {
        VkStencilFaceFlags f = face ? VK_STENCIL_FACE_BACK_BIT : VK_STENCIL_FACE_FRONT_BIT;
        if (have & HAVE_STENCIL_REF) NEXT(vkCmdSetStencilReference)(cmd, f, s->stencil_ref[face]);
        if (have & HAVE_STENCIL_CMP) NEXT(vkCmdSetStencilCompareMask)(cmd, f, s->stencil_cmp[face]);
        if (have & HAVE_STENCIL_WR) NEXT(vkCmdSetStencilWriteMask)(cmd, f, s->stencil_wr[face]);
    }
    if (have & HAVE_DEPTH_BIAS) NEXT(vkCmdSetDepthBias)(cmd, s->bias[0], s->bias[1], s->bias[2]);
    if (have & HAVE_LINE_WIDTH) NEXT(vkCmdSetLineWidth)(cmd, s->line_width);
    if (have & HAVE_DEPTH_BOUNDS) NEXT(vkCmdSetDepthBounds)(cmd, s->bounds[0], s->bounds[1]);
    return;
driver:
    NEXT(vkCmdClearAttachments)(cmd, na, att, nr, rects);
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateInstance(const VkInstanceCreateInfo *info, const VkAllocationCallbacks *alloc,
                     VkInstance *instance) {
    VkLayerInstanceCreateInfo *chain = (VkLayerInstanceCreateInfo *)info->pNext;
    while (chain && !(chain->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
                      chain->function == VK_LAYER_LINK_INFO))
        chain = (VkLayerInstanceCreateInfo *)chain->pNext;
    if (!chain) return VK_ERROR_INITIALIZATION_FAILED;
    next_gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;
    PFN_vkCreateInstance create = (PFN_vkCreateInstance)next_gipa(NULL, "vkCreateInstance");
    size_query_setup();
    VkResult r = create(info, alloc, instance);
    if (r == VK_SUCCESS) g_instance = *instance;
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateDevice(VkPhysicalDevice phys, const VkDeviceCreateInfo *info,
                   const VkAllocationCallbacks *alloc, VkDevice *device) {
    VkLayerDeviceCreateInfo *chain = (VkLayerDeviceCreateInfo *)info->pNext;
    while (chain && !(chain->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
                      chain->function == VK_LAYER_LINK_INFO))
        chain = (VkLayerDeviceCreateInfo *)chain->pNext;
    if (!chain) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    next_gdpa = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;
    VkPhysicalDeviceProperties props;
    ((PFN_vkGetPhysicalDeviceProperties)gipa(g_instance, "vkGetPhysicalDeviceProperties"))(phys, &props);
    g_max_sampled_images = props.limits.maxPerStageDescriptorSampledImages;
    g_phys = phys;
    g_image_format_props = (PFN_vkGetPhysicalDeviceImageFormatProperties)gipa(g_instance, "vkGetPhysicalDeviceImageFormatProperties");
    PFN_vkCreateDevice create = (PFN_vkCreateDevice)gipa(NULL, "vkCreateDevice");
    VkResult r = create(phys, info, alloc, device);
    if (r == VK_SUCCESS) g_device = *device;
    return r;
}

static const struct { const char *name; PFN_vkVoidFunction fn; } clear_hooks[] = {
    { "vkCreateRenderPass", (PFN_vkVoidFunction)layer_CreateRenderPass },
    { "vkCreateRenderPass2", (PFN_vkVoidFunction)layer_CreateRenderPass2 },
    { "vkCreateRenderPass2KHR", (PFN_vkVoidFunction)layer_CreateRenderPass2 },
    { "vkDestroyRenderPass", (PFN_vkVoidFunction)layer_DestroyRenderPass },
    { "vkCreateFramebuffer", (PFN_vkVoidFunction)layer_CreateFramebuffer },
    { "vkDestroyFramebuffer", (PFN_vkVoidFunction)layer_DestroyFramebuffer },
    { "vkDestroyDevice", (PFN_vkVoidFunction)layer_DestroyDevice },
    { "vkBeginCommandBuffer", (PFN_vkVoidFunction)layer_BeginCommandBuffer },
    { "vkCmdBeginRenderPass", (PFN_vkVoidFunction)layer_CmdBeginRenderPass },
    { "vkCmdBeginRenderPass2", (PFN_vkVoidFunction)layer_CmdBeginRenderPass2 },
    { "vkCmdBeginRenderPass2KHR", (PFN_vkVoidFunction)layer_CmdBeginRenderPass2 },
    { "vkCmdNextSubpass", (PFN_vkVoidFunction)layer_CmdNextSubpass },
    { "vkCmdNextSubpass2", (PFN_vkVoidFunction)layer_CmdNextSubpass2 },
    { "vkCmdNextSubpass2KHR", (PFN_vkVoidFunction)layer_CmdNextSubpass2 },
    { "vkCmdEndRenderPass", (PFN_vkVoidFunction)layer_CmdEndRenderPass },
    { "vkCmdEndRenderPass2", (PFN_vkVoidFunction)layer_CmdEndRenderPass2 },
    { "vkCmdEndRenderPass2KHR", (PFN_vkVoidFunction)layer_CmdEndRenderPass2 },
    { "vkCmdExecuteCommands", (PFN_vkVoidFunction)layer_CmdExecuteCommands },
    { "vkCmdBindPipeline", (PFN_vkVoidFunction)layer_CmdBindPipeline },
    { "vkCmdDraw", (PFN_vkVoidFunction)layer_CmdDraw },
    { "vkCmdDrawIndexed", (PFN_vkVoidFunction)layer_CmdDrawIndexed },
    { "vkCmdDrawIndirect", (PFN_vkVoidFunction)layer_CmdDrawIndirect },
    { "vkCmdDrawIndexedIndirect", (PFN_vkVoidFunction)layer_CmdDrawIndexedIndirect },
    { "vkCmdDispatch", (PFN_vkVoidFunction)layer_CmdDispatch },
    { "vkCmdDispatchIndirect", (PFN_vkVoidFunction)layer_CmdDispatchIndirect },
    { "vkCmdSetViewport", (PFN_vkVoidFunction)layer_CmdSetViewport },
    { "vkCmdSetScissor", (PFN_vkVoidFunction)layer_CmdSetScissor },
    { "vkCmdSetBlendConstants", (PFN_vkVoidFunction)layer_CmdSetBlendConstants },
    { "vkCmdSetStencilReference", (PFN_vkVoidFunction)layer_CmdSetStencilReference },
    { "vkCmdSetStencilCompareMask", (PFN_vkVoidFunction)layer_CmdSetStencilCompareMask },
    { "vkCmdSetStencilWriteMask", (PFN_vkVoidFunction)layer_CmdSetStencilWriteMask },
    { "vkCmdSetDepthBias", (PFN_vkVoidFunction)layer_CmdSetDepthBias },
    { "vkCmdSetLineWidth", (PFN_vkVoidFunction)layer_CmdSetLineWidth },
    { "vkCmdSetDepthBounds", (PFN_vkVoidFunction)layer_CmdSetDepthBounds },
    { "vkCmdClearAttachments", (PFN_vkVoidFunction)layer_CmdClearAttachments },
    { "vkCmdBeginQuery", (PFN_vkVoidFunction)layer_CmdBeginQuery },
    { "vkCmdEndQuery", (PFN_vkVoidFunction)layer_CmdEndQuery },
    { "vkAllocateCommandBuffers", (PFN_vkVoidFunction)layer_AllocateCommandBuffers },
    { "vkFreeCommandBuffers", (PFN_vkVoidFunction)layer_FreeCommandBuffers },
    { "vkDestroyCommandPool", (PFN_vkVoidFunction)layer_DestroyCommandPool },
    { "vkDestroyPipeline", (PFN_vkVoidFunction)layer_DestroyPipeline },
};

static PFN_vkVoidFunction device_hook(const char *name) {
    for (size_t i = 0; i < sizeof clear_hooks / sizeof *clear_hooks; i++)
        if (!strcmp(name, clear_hooks[i].name)) return clear_hooks[i].fn;
    if (!strcmp(name, "vkCreateShaderModule")) return (PFN_vkVoidFunction)layer_CreateShaderModule;
    if (!strcmp(name, "vkDestroyShaderModule")) return (PFN_vkVoidFunction)layer_DestroyShaderModule;
    if (!strcmp(name, "vkCreateDescriptorSetLayout")) return (PFN_vkVoidFunction)layer_CreateDescriptorSetLayout;
    if (!strcmp(name, "vkDestroyDescriptorSetLayout")) return (PFN_vkVoidFunction)layer_DestroyDescriptorSetLayout;
    if (!strcmp(name, "vkCreatePipelineLayout")) return (PFN_vkVoidFunction)layer_CreatePipelineLayout;
    if (!strcmp(name, "vkDestroyPipelineLayout")) return (PFN_vkVoidFunction)layer_DestroyPipelineLayout;
    if (!strcmp(name, "vkCreateGraphicsPipelines")) return (PFN_vkVoidFunction)layer_CreateGraphicsPipelines;
    if (!strcmp(name, "vkCreateComputePipelines")) return (PFN_vkVoidFunction)layer_CreateComputePipelines;
    if (!strcmp(name, "vkCreateImage")) return (PFN_vkVoidFunction)layer_CreateImage;
    if (!strcmp(name, "vkDestroyImage")) return (PFN_vkVoidFunction)layer_DestroyImage;
    if (!strcmp(name, "vkCreateImageView")) return (PFN_vkVoidFunction)layer_CreateImageView;
    if (!strcmp(name, "vkDestroyImageView")) return (PFN_vkVoidFunction)layer_DestroyImageView;
    if (!strcmp(name, "vkAllocateDescriptorSets")) return (PFN_vkVoidFunction)layer_AllocateDescriptorSets;
    if (!strcmp(name, "vkFreeDescriptorSets")) return (PFN_vkVoidFunction)layer_FreeDescriptorSets;
    if (!strcmp(name, "vkResetDescriptorPool")) return (PFN_vkVoidFunction)layer_ResetDescriptorPool;
    if (!strcmp(name, "vkDestroyDescriptorPool")) return (PFN_vkVoidFunction)layer_DestroyDescriptorPool;
    if (!strcmp(name, "vkUpdateDescriptorSets")) return (PFN_vkVoidFunction)layer_UpdateDescriptorSets;
    if (!strcmp(name, "vkCreateSampler")) return (PFN_vkVoidFunction)layer_CreateSampler;
    if (!strcmp(name, "vkDestroySampler")) return (PFN_vkVoidFunction)layer_DestroySampler;
    return NULL;
}

EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device, const char *name);

EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetInstanceProcAddr(VkInstance instance, const char *name) {
    if (!strcmp(name, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)vkGetInstanceProcAddr;
    if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)vkGetDeviceProcAddr;
    if (!strcmp(name, "vkCreateInstance")) return (PFN_vkVoidFunction)layer_CreateInstance;
    if (!strcmp(name, "vkCreateDevice")) return (PFN_vkVoidFunction)layer_CreateDevice;
    if (!strcmp(name, "vkGetPhysicalDeviceFormatProperties"))
        return (PFN_vkVoidFunction)layer_GetPhysicalDeviceFormatProperties;
    if (!strcmp(name, "vkGetPhysicalDeviceFormatProperties2") || !strcmp(name, "vkGetPhysicalDeviceFormatProperties2KHR"))
        return (PFN_vkVoidFunction)layer_GetPhysicalDeviceFormatProperties2;
    if (!strcmp(name, "vkGetPhysicalDeviceImageFormatProperties"))
        return (PFN_vkVoidFunction)layer_GetPhysicalDeviceImageFormatProperties;
    if (!strcmp(name, "vkGetPhysicalDeviceImageFormatProperties2") || !strcmp(name, "vkGetPhysicalDeviceImageFormatProperties2KHR"))
        return (PFN_vkVoidFunction)layer_GetPhysicalDeviceImageFormatProperties2;
    if (!strcmp(name, "vkGetPhysicalDeviceExternalBufferProperties") || !strcmp(name, "vkGetPhysicalDeviceExternalBufferPropertiesKHR"))
        return (PFN_vkVoidFunction)layer_GetPhysicalDeviceExternalBufferProperties;
    PFN_vkVoidFunction hook = device_hook(name), next = next_gipa ? next_gipa(instance, name) : NULL;
    return hook && next ? hook : next;
}

EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetDeviceProcAddr(VkDevice device, const char *name) {
    if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)vkGetDeviceProcAddr;
    PFN_vkVoidFunction hook = device_hook(name), next = next_gdpa(device, name);
    return hook && next ? hook : next;
}

EXPORT VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *v) {
    if (v->loaderLayerInterfaceVersion > 2) v->loaderLayerInterfaceVersion = 2;
    v->pfnGetInstanceProcAddr = vkGetInstanceProcAddr;
    v->pfnGetDeviceProcAddr = vkGetDeviceProcAddr;
    v->pfnGetPhysicalDeviceProcAddr = NULL;
    return VK_SUCCESS;
}
