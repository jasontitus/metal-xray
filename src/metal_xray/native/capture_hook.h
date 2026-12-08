#ifndef METAL_XRAY_CAPTURE_HOOK_H
#define METAL_XRAY_CAPTURE_HOOK_H

#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <dlfcn.h>
#include <pthread.h>

/* request_context(command, NULL, JSON) precedes the first encoder and is
 * immutable: {id,verified:true,phase?,token_position?,batch_size?,cache?,speculation?}.
 * Unknown phase is omitted. Workers must explicitly propagate causal context. */
#define MXRAY_CAPTURE_CONTEXT_VERSION 1
#ifdef __cplusplus
extern "C" {
#endif

typedef void (*mxray_event_function)(const char *, const void *, const void *,
                                     const char *, const void *, size_t);
static mxray_event_function mxray_event_target;
typedef int (*mxray_host_quiesce_function)(void);
static mxray_host_quiesce_function mxray_host_quiesce_target;
static pthread_once_t mxray_event_once = PTHREAD_ONCE_INIT;

static void mxray_load_capture(void) {
    const char *path = getenv("METAL_XRAY_CAPTURE_LIBRARY");
    if (!path) return;
    void *library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!library) {
        fprintf(stderr, "metal-xray: configured capture library failed: %s\n", dlerror());
        abort();
    }
    void *symbol = dlsym(library, "metal_xray_capture_event");
    if (!symbol) {
        fprintf(stderr, "metal-xray: configured library has no capture entry point: %s\n", dlerror());
        abort();
    }
    memcpy(&mxray_event_target, &symbol, sizeof(mxray_event_target));
    symbol = dlsym(library, "metal_xray_capture_needs_host_quiesce");
    if (!symbol) {
        fprintf(stderr, "metal-xray: configured library has no host quiescence query: %s\n", dlerror());
        abort();
    }
    memcpy(&mxray_host_quiesce_target, &symbol, sizeof(mxray_host_quiesce_target));
}

static inline void mxray_event(const char *event, const void *object,
                               const void *related, const char *json,
                               const void *bytes, size_t length) {
    pthread_once(&mxray_event_once, mxray_load_capture);
    if (mxray_event_target) mxray_event_target(event, object, related, json, bytes, length);
}

/* The engine must close/submit/wait through its own APIs after this returns.
 * No runtime lock is held while it does so; incomplete windows fail at close. */
static inline int mxray_capture_needs_host_quiesce(void) {
    pthread_once(&mxray_event_once, mxray_load_capture);
    return mxray_host_quiesce_target ? mxray_host_quiesce_target() : 0;
}

#ifdef __cplusplus
}
#endif
#endif
