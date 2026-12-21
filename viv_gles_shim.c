// SPDX-License-Identifier: GPL-2.0-only
/*
 * LD_PRELOAD shim for imx-gpu-viv 6.4.11 GLES/EGL defects: two heap errors,
 * stale advanced blend output, module-scope variables lost across a call,
 * for loops with a continue and no increment that are compiled wrong and
 * gradients that come out speckled with mediump floats.
 *
 * gcc -O2 -fPIC -shared -o libviv_gles_shim.so viv_gles_shim.c -ldl
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Each switch is read once: gcoOS_Allocate is called often, and getenv is not safe against a
 * concurrent setenv. */
#define enabled(off_var) ({ static int on_ = -1; if (on_ < 0) on_ = getenv(off_var) == NULL; on_; })

static void *driver_fn(const char *library, const char *name) {
    void *fn = dlsym(RTLD_NEXT, name);
    void *handle = fn ? NULL : dlopen(library, RTLD_LAZY | RTLD_NOLOAD);
    return handle ? dlsym(handle, name) : fn;
}

#define TABLE_BYTES 1280
#define PADDED_BYTES 8192

int gcoOS_Allocate(void *os, size_t bytes, void **memory) {
    static int (*real)(void *, size_t, void **);
    if (!real) real = driver_fn("libGAL.so", "gcoOS_Allocate");
    if (!real) return -1;
    if (bytes != TABLE_BYTES || !enabled("VIV_NO_UNIFORM_TABLE_PAD")) return real(os, bytes, memory);
    int status = real(os, PADDED_BYTES, memory);
    if (status >= 0 && memory && *memory) memset((char *)*memory + TABLE_BYTES, 0xff, PADDED_BYTES - TABLE_BYTES);
    return status;
}

#define MAX_DEAD 256
static pthread_mutex_t dead_lock = PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP;
static void *dead[MAX_DEAD];
static unsigned dead_next;

static int is_dead(void *device, int forget) {
    int found = 0;
    if (!device || !enabled("VIV_NO_GBM_DESTROY_GUARD")) return 0;
    pthread_mutex_lock(&dead_lock);
    for (int i = 0; i < MAX_DEAD; i++) {
        if (dead[i] != device) continue;
        found = 1;
        if (forget) dead[i] = NULL;
    }
    pthread_mutex_unlock(&dead_lock);
    return found;
}

void *gbm_create_device(int fd) {
    static void *(*real)(int);
    if (!real) real = driver_fn("libgbm.so.1", "gbm_create_device");
    if (!real) return NULL;
    pthread_mutex_lock(&dead_lock);
    void *device = real(fd);
    is_dead(device, 1);
    pthread_mutex_unlock(&dead_lock);
    return device;
}

int gbm_device_get_fd(void *device) {
    static int (*real)(void *);
    if (!real) real = driver_fn("libgbm.so.1", "gbm_device_get_fd");
    if (!real) return -1;
    return is_dead(device, 0) ? -1 : real(device);
}

void gbm_device_destroy(void *device) {
    static void (*real)(void *);
    if (!real) real = driver_fn("libgbm.so.1", "gbm_device_destroy");
    if (!real) return;
    pthread_mutex_lock(&dead_lock);
    if (!is_dead(device, 0)) {
        real(device);
        dead[dead_next++ % MAX_DEAD] = device;
    }
    pthread_mutex_unlock(&dead_lock);
}

#define GL_TEXTURE_2D 0x0DE1
#define GL_TEXTURE_MIN_FILTER 0x2801
#define GL_TEXTURE_BINDING_2D 0x8069
#define GL_FRAMEBUFFER_BINDING 0x8CA6
#define GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE 0x8CD0
#define GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME 0x8CD1
#define GL_COLOR_ATTACHMENT0 0x8CE0
#define GL_FRAMEBUFFER 0x8D40
#define GL_TEXTURE 0x1702
#define GL_MULTIPLY_KHR 0x9294
#define GL_HSL_LUMINOSITY_KHR 0x92B0
#define GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE 0x8CD3
#define MAX_TEX (1u << 20) /* 128 KB of bits, touched only where names are used */

static unsigned char tex2d[MAX_TEX / 8];

static void mark_2d(unsigned texture, int on) {
    if (texture >= MAX_TEX) return;
    if (on) __atomic_or_fetch(&tex2d[texture / 8], 1 << (texture % 8), __ATOMIC_RELAXED);
    else __atomic_and_fetch(&tex2d[texture / 8], ~(1 << (texture % 8)), __ATOMIC_RELAXED);
}

static void *gl_fn(const char *name) {
    void *fn = driver_fn("libGLESv2.so.2", name);
    void (*(*lookup)(const char *))(void) = fn ? NULL : driver_fn("libEGL.so.1", "eglGetProcAddress");
    return lookup ? (void *)lookup(name) : fn;
}

static void touch_blend_target(void) {
    static void (*get_int)(unsigned, int *);
    static void (*get_att)(unsigned, unsigned, unsigned, int *);
    static void (*bind)(unsigned, unsigned);
    static void (*get_par)(unsigned, unsigned, int *);
    static void (*set_par)(unsigned, unsigned, int);
    int fbo = 0, type = 0, name = 0, bound = 0, filter = 0, face = 0;
    if (!set_par) {
        get_int = gl_fn("glGetIntegerv");
        get_att = gl_fn("glGetFramebufferAttachmentParameteriv");
        bind = gl_fn("glBindTexture");
        get_par = gl_fn("glGetTexParameteriv");
        set_par = gl_fn("glTexParameteri");
    }
    if (!get_int || !get_att || !bind || !get_par || !set_par) return;
    get_int(GL_FRAMEBUFFER_BINDING, &fbo);
    if (!fbo) return;
    get_att(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE, &type);
    if (type != GL_TEXTURE) return;
    get_att(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME, &name);
    if (name <= 0 || (unsigned)name >= MAX_TEX || !(tex2d[name / 8] & (1 << (name % 8)))) return;
    /* Texture names belong to a share group and the marks to the process: another context may
     * have a cube map under a name marked 2D here, and binding that as 2D is an error. */
    get_att(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE, &face);
    if (face) return;
    get_int(GL_TEXTURE_BINDING_2D, &bound);
    bind(GL_TEXTURE_2D, name);
    get_par(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, &filter);
    set_par(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
    bind(GL_TEXTURE_2D, bound);
}

void glFramebufferTexture2D(unsigned target, unsigned attachment, unsigned textarget, unsigned texture, int level) {
    static void (*real)(unsigned, unsigned, unsigned, unsigned, int);
    if (!real) real = gl_fn("glFramebufferTexture2D");
    if (textarget == GL_TEXTURE_2D) mark_2d(texture, 1);
    if (real) real(target, attachment, textarget, texture, level);
}

void glDeleteTextures(int n, const unsigned *textures) {
    static void (*real)(int, const unsigned *);
    if (!real) real = gl_fn("glDeleteTextures");
    for (int i = 0; textures && i < n; i++) mark_2d(textures[i], 0);
    if (real) real(n, textures);
}

void glBlendEquation(unsigned mode) {
    static void (*real)(unsigned);
    if (!real) real = gl_fn("glBlendEquation");
    if (!real) return;
    real(mode);
    if (mode >= GL_MULTIPLY_KHR && mode <= GL_HSL_LUMINOSITY_KHR && enabled("VIV_NO_BLEND_TOUCH")) touch_blend_target();
}

#define GL_COMPILE_STATUS 0x8B81
#define MAX_GLOBALS 32
#define MAX_FUNCS 128

struct span { size_t at, len; };

static int ident_char(char c) { return isalnum((unsigned char)c) || c == '_'; }

static size_t skip_space(const char *s, size_t i, size_t end) {
    while (i < end && isspace((unsigned char)s[i])) i++;
    return i;
}

static int word_is(const char *s, struct span w, const char *list) {
    for (const char *p = list; *p; p += strlen(p) + 1)
        if (strlen(p) == w.len && !memcmp(s + w.at, p, w.len)) return 1;
    return 0;
}

static struct span next_word(const char *s, size_t i, size_t end) {
    struct span w = { skip_space(s, i, end), 0 };
    while (w.at + w.len < end && ident_char(s[w.at + w.len])) w.len++;
    return w;
}

static int has_word(const char *s, size_t from, size_t to, struct span w) {
    for (size_t i = from; i + w.len <= to; i++)
        if (!memcmp(s + i, s + w.at, w.len) && (i == from || !ident_char(s[i - 1])) &&
            (i + w.len == to || !ident_char(s[i + w.len]))) return 1;
    return 0;
}

static void add_globals(const char *s, size_t from, size_t to, struct span *names, int *n) {
    static const char skip[] = "uniform\0in\0out\0inout\0const\0attribute\0varying\0layout\0precision\0struct\0"
                               "flat\0smooth\0centroid\0invariant\0precise\0buffer\0shared\0patch\0sample\0";
    static const char prec[] = "highp\0mediump\0lowp\0";
    struct span w = next_word(s, from, to);
    if (!w.len || isdigit((unsigned char)s[w.at]) || word_is(s, w, skip)) return;
    if (word_is(s, w, prec)) w = next_word(s, w.at + w.len, to);
    if (!w.len) return;
    size_t i = w.at + w.len;
    for (int depth = 0;;) {
        struct span name = next_word(s, i, to);
        size_t after = skip_space(s, name.at + name.len, to);
        if (!name.len || isdigit((unsigned char)s[name.at]) || (after < to && !strchr("=,[", s[after]))) return;
        if (*n < MAX_GLOBALS) names[(*n)++] = name;
        for (i = after; i < to && (depth || s[i] != ','); i++) {
            if (strchr("([{", s[i])) depth++;
            else if (strchr(")]}", s[i])) depth--;
        }
        if (i >= to) return;
        i++;
    }
}

static char *keep_globals(const char *src) {
    const char *version = strstr(src, "#version");
    if (!version || atoi(version + 8) < 300) return NULL;
    size_t len = strlen(src), stmt = 0, extra = 0;
    struct span names[MAX_GLOBALS], funcs[MAX_FUNCS], params[MAX_FUNCS];
    int n_names = 0, n_funcs = 0, known[MAX_FUNCS], depth = 0, paren = 0, cond = 0, line_start = 1;
    for (size_t i = 0; i < len; i++) {
        char c = src[i];
        if (line_start && c == '#') {
            struct span d = next_word(src, i + 1, len);
            if (d.len >= 2 && !memcmp(src + d.at, "if", 2)) cond++;
            else if (d.len == 5 && !memcmp(src + d.at, "endif", 5)) cond--;
            /* to the end of the directive; a backslash continues it, also before CR LF */
            while (i < len && (src[i] != '\n' || src[i - 1] == '\\' || (src[i - 1] == '\r' && src[i - 2] == '\\'))) i++;
            if (!depth && !paren) stmt = i + 1;
            continue;
        }
        if (c == '/' && src[i + 1] == '/') {
            while (i < len && src[i] != '\n') i++;
            line_start = 1;
            continue;
        }
        if (c == '/' && src[i + 1] == '*') {
            const char *e = strstr(src + i + 2, "*/");
            if (!e) return NULL;
            i = (size_t)(e - src) + 1;
            continue;
        }
        if (c == '\n') { line_start = 1; continue; }
        if (!isspace((unsigned char)c)) line_start = 0;
        if (c == '(') paren++;
        else if (c == ')') paren--;
        else if (c == '{') {
            size_t b = i;
            while (b > stmt && isspace((unsigned char)src[b - 1])) b--;
            if (!depth && !paren && b > stmt && src[b - 1] == ')' && n_funcs < MAX_FUNCS) {
                size_t open = b - 1;
                for (int d = 0; open > stmt; open--) {
                    if (src[open] == ')') d++;
                    else if (src[open] == '(' && !--d) break;
                }
                funcs[n_funcs] = (struct span){ i + 1, 0 };
                params[n_funcs] = (struct span){ open, b - open };
                known[n_funcs++] = n_names;
            }
            depth++;
        } else if (c == '}') {
            if (!--depth && !paren) stmt = i + 1;
        } else if (c == ';' && !depth && !paren) {
            if (!cond) add_globals(src, stmt, i, names, &n_names);
            stmt = i + 1;
        }
        if (depth < 0 || paren < 0) return NULL;
    }
    if (!n_names || !n_funcs || depth || paren) return NULL;
    for (int k = 0; k < n_names; k++) extra += 2 * names[k].len + 5;
    char *out = malloc(len + n_funcs * extra + 1), *o = out;
    if (!out) return NULL;
    size_t done = 0;
    int touched = 0;
    for (int f = 0; f < n_funcs; f++) {
        memcpy(o, src + done, funcs[f].at - done);
        o += funcs[f].at - done;
        done = funcs[f].at;
        for (int k = 0; k < known[f]; k++) {
            if (has_word(src, params[f].at, params[f].at + params[f].len, names[k])) continue;
            o += sprintf(o, " %.*s = %.*s;", (int)names[k].len, src + names[k].at, (int)names[k].len, src + names[k].at);
            touched = 1;
        }
    }
    strcpy(o, src + done);
    if (touched) return out;
    free(out);
    return NULL;
}

/* A for loop with no increment expression and a continue in its body crashes the link when the
 * continue ends the body, and otherwise loops forever on the GPU, which then takes a reboot.
 * With a constant as the increment the same loop compiles correctly, so write one into every
 * such header, whatever the body and the GLSL version. Returns the new text, or NULL if
 * nothing changed or there is no memory.
 * Limits: a header that a preprocessor directive or a line continuation runs through, and a
 * loop written through a macro, are left alone. */
static char *fill_increment(const char *src) {
    size_t len = strlen(src);
    /* one more byte for each header changed, and that is at least "for(;)" */
    char *out = malloc(len + len / 6 + 1), *o = out, last = 0;
    int keyword = 0, depth = 0, touched = 0; /* depth: parentheses open in a for header */
    if (!out) return NULL;
    for (size_t i = 0; i < len; i++) {
        char c = src[i];
        if (c == '/' && (src[i + 1] == '/' || src[i + 1] == '*')) {
            const char *e = src[i + 1] == '/' ? strchr(src + i, '\n') : strstr(src + i + 2, "*/");
            size_t stop = !e ? len : (size_t)(e - src) + (src[i + 1] == '*' ? 2 : 0);
            memcpy(o, src + i, stop - i);
            o += stop - i;
            i = stop - 1;
            continue;
        }
        if (depth) {
            if (c == '(') depth++;
            else if (c == '#') depth = 0;
            else if (c == ')' && !--depth && last == ';') {
                *o++ = '0';
                touched = 1;
            }
            if (!isspace((unsigned char)c)) last = c;
        } else if (keyword && c == '(') {
            depth = 1;
            last = c;
        }
        if (!isspace((unsigned char)c)) /* the r of a for that is a word of its own */
            keyword = !depth && i >= 2 && !memcmp(src + i - 2, "for", 3) &&
                      (i == 2 || !ident_char(src[i - 3])) && !ident_char(src[i + 1]);
        *o++ = c;
    }
    *o = 0;
    if (touched) return out;
    free(out);
    return NULL;
}

/* With mediump as the default float precision Impeller's gradient shaders draw stray pixels
 * along the colour stops. With highp they draw none, and the GPU runs both at the same speed,
 * so make highp the default wherever a shader asks for mediump. Variables that name mediump
 * themselves keep it. Changes the text in place and returns whether it did. */
static int raise_precision(char *s) {
    int touched = 0;
    for (char *p = s; (p = strstr(p, "mediump")); p += 7) {
        char *b = p, *a = p + 7;
        while (b > s && isspace((unsigned char)b[-1])) b--;
        while (isspace((unsigned char)*a)) a++;
        if (b == p || a == p + 7 || b - s < 9 || memcmp(b - 9, "precision", 9) ||
            (b - s > 9 && ident_char(b[-10])) || strncmp(a, "float", 5) || ident_char(a[5]))
            continue;
        memcpy(p, "highp  ", 7);
        touched = 1;
    }
    return touched;
}

void glShaderSource(unsigned shader, int count, const char *const *string, const int *length) {
    static void (*real)(unsigned, int, const char *const *, const int *);
    if (!real) real = gl_fn("glShaderSource");
    if (!real) return;
    char *joined = NULL, *filled = NULL, *fixed = NULL;
    int keep = enabled("VIV_NO_GLOBAL_KEEP"), fill = enabled("VIV_NO_LOOP_INCREMENT");
    int raise = enabled("VIV_NO_HIGH_PRECISION"), raised = 0;
    size_t total = 0;
    for (int i = 0; string && i < count; i++)
        total += !string[i] ? 0 : length && length[i] >= 0 ? (size_t)length[i] : strlen(string[i]);
    if (total && (keep || fill || raise) && (joined = malloc(total + 1))) {
        char *o = joined;
        for (int i = 0; i < count; i++) {
            size_t n = !string[i] ? 0 : length && length[i] >= 0 ? (size_t)length[i] : strlen(string[i]);
            if (n) memcpy(o, string[i], n);
            o += n;
        }
        *o = 0;
        if (strlen(joined) == total) {
            if (raise) raised = raise_precision(joined);
            if (fill) filled = fill_increment(joined);
            if (keep) fixed = keep_globals(filled ? filled : joined);
        }
    }
    if (!fixed && !filled && !raised) {
        free(joined);
        real(shader, count, string, length);
        return;
    }
    /* Try the rewritten text now and go back if it does not compile: first to the text without
     * the assignments, then to the one with only the precision raised, then to the original. Doing
     * it here needs no record of the original that a later glCompileShader would have to find,
     * from whichever context or thread it is called. The application compiles again. */
    void (*compile)(unsigned) = gl_fn("glCompileShader");
    void (*get)(unsigned, unsigned, int *) = gl_fn("glGetShaderiv");
    const char *texts[] = { fixed, filled, raised ? joined : NULL };
    int ok = 0;
    for (int i = 0; i < 3 && !ok && compile && get; i++) {
        if (!texts[i]) continue;
        real(shader, 1, &texts[i], NULL);
        compile(shader);
        get(shader, GL_COMPILE_STATUS, &ok);
    }
    if (!ok) real(shader, count, string, length);
    free(joined);
    free(filled);
    free(fixed);
}

void (*eglGetProcAddress(const char *name))(void) {
    static void (*(*real)(const char *))(void);
    if (!real) real = driver_fn("libEGL.so.1", "eglGetProcAddress");
    void (*fn)(void) = real ? real(name) : NULL;
    if (!fn || !name) return fn;
    if (!strcmp(name, "glFramebufferTexture2D")) return (void (*)(void))glFramebufferTexture2D;
    if (!strcmp(name, "glDeleteTextures")) return (void (*)(void))glDeleteTextures;
    if (!strcmp(name, "glBlendEquation")) return (void (*)(void))glBlendEquation;
    if (!strcmp(name, "glShaderSource")) return (void (*)(void))glShaderSource;
    return fn;
}
