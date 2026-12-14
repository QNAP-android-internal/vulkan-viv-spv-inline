// SPDX-License-Identifier: GPL-2.0-only
/*
 * LD_PRELOAD shim for two imx-gpu-viv 6.4.11 GLES/EGL heap defects.
 *
 * gcc -O2 -fPIC -shared -o libviv_gles_shim.so viv_gles_shim.c -ldl
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

static int enabled(const char *off_var) { return getenv(off_var) == NULL; }

#define TABLE_BYTES 1280
#define PADDED_BYTES 8192

int gcoOS_Allocate(void *os, size_t bytes, void **memory) {
    static int (*real)(void *, size_t, void **);
    if (!real) real = dlsym(RTLD_NEXT, "gcoOS_Allocate");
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
    if (!real) real = dlsym(RTLD_NEXT, "gbm_create_device");
    pthread_mutex_lock(&dead_lock);
    void *device = real(fd);
    is_dead(device, 1);
    pthread_mutex_unlock(&dead_lock);
    return device;
}

int gbm_device_get_fd(void *device) {
    static int (*real)(void *);
    if (!real) real = dlsym(RTLD_NEXT, "gbm_device_get_fd");
    return is_dead(device, 0) ? -1 : real(device);
}

void gbm_device_destroy(void *device) {
    static void (*real)(void *);
    if (!real) real = dlsym(RTLD_NEXT, "gbm_device_destroy");
    pthread_mutex_lock(&dead_lock);
    if (!is_dead(device, 0)) {
        real(device);
        dead[dead_next++ % MAX_DEAD] = device;
    }
    pthread_mutex_unlock(&dead_lock);
}
