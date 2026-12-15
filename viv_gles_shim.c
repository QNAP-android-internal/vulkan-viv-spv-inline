// SPDX-License-Identifier: GPL-2.0-only
/*
 * LD_PRELOAD shim for imx-gpu-viv 6.4.11 GLES/EGL defects: two heap errors
 * and stale advanced blend output.
 *
 * gcc -O2 -fPIC -shared -o libviv_gles_shim.so viv_gles_shim.c -ldl
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

static int enabled(const char *off_var) { return getenv(off_var) == NULL; }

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
#define MAX_TEX 65536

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
    int fbo = 0, type = 0, name = 0, bound = 0, filter = 0;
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
    if (name <= 0 || name >= MAX_TEX || !(tex2d[name / 8] & (1 << (name % 8)))) return;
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

void (*eglGetProcAddress(const char *name))(void) {
    static void (*(*real)(const char *))(void);
    if (!real) real = driver_fn("libEGL.so.1", "eglGetProcAddress");
    void (*fn)(void) = real ? real(name) : NULL;
    if (!fn || !name) return fn;
    if (!strcmp(name, "glFramebufferTexture2D")) return (void (*)(void))glFramebufferTexture2D;
    if (!strcmp(name, "glDeleteTextures")) return (void (*)(void))glDeleteTextures;
    if (!strcmp(name, "glBlendEquation")) return (void (*)(void))glBlendEquation;
    return fn;
}
