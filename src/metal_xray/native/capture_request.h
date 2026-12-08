// C ABI shared by admission scopes and actual engine worker snapshots.
#pragma once
#include <stddef.h>
#include <stdint.h>
#if defined(__GNUC__)
#define MXRAY_REQUEST_API __attribute__((visibility("default")))
#else
#define MXRAY_REQUEST_API
#endif
#ifdef __cplusplus
extern "C" {
#endif
MXRAY_REQUEST_API const char *mxray_request_current(void);
MXRAY_REQUEST_API void mxray_request_set(const char *json);
MXRAY_REQUEST_API void mxray_request_begin(const unsigned char *id, size_t length, const char *phase,
                                          uint64_t position, uint64_t cached, size_t batch);
MXRAY_REQUEST_API void mxray_request_end(void);
MXRAY_REQUEST_API void mxray_request_bind(const void *object, int encoder);
MXRAY_REQUEST_API void mxray_request_speculation(int mtp, int drafter, int disabled,
                                                uint64_t attempted, uint64_t accepted);
#ifdef __cplusplus
}
#endif
#ifdef MXRAY_REQUEST_IMPLEMENTATION
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __cplusplus
#define MXRAY_TLS thread_local
#else
#define MXRAY_TLS _Thread_local
#endif
static MXRAY_TLS char mxray_context[2048];
static MXRAY_TLS char mxray_scopes[16][2048];
static MXRAY_TLS unsigned mxray_depth;
static int mxray_request_enabled(void) { return getenv("METAL_XRAY_CAPTURE_LIBRARY") != NULL; }
const char *mxray_request_current(void) {
    return mxray_context[0] ? mxray_context : "{\"verified\":false}";
}
void mxray_request_set(const char *json) {
    if (!mxray_request_enabled()) return;
    size_t n = strlen(json);
    if (n >= sizeof(mxray_context)) {
        mxray_event("unsupported", NULL, NULL, "{\"reason\":\"producer request context overflow\"}", NULL, 0);
        mxray_context[0] = 0;
        return;
    }
    memcpy(mxray_context, json, n + 1);
}
void mxray_request_begin(const unsigned char *id, size_t length, const char *phase,
                         uint64_t position, uint64_t cached, size_t batch) {
    if (!mxray_request_enabled()) return;
    if (mxray_depth < 16) memcpy(mxray_scopes[mxray_depth], mxray_context, sizeof(mxray_context));
    ++mxray_depth;
    mxray_context[0] = 0;
    if (mxray_depth > 16 || length > 256) {
        mxray_event("unsupported", NULL, NULL, "{\"reason\":\"producer request scope bound exceeded\"}", NULL, 0);
        return;
    }
    if (!length || batch != 1) return; // Shared batches have no single owner.
    char *p = mxray_context;
    const char prefix[] = "{\"verified\":true,\"id\":\"";
    memcpy(p, prefix, sizeof(prefix) - 1); p += sizeof(prefix) - 1;
    const char *hex = "0123456789abcdef";
    for (size_t i = 0; i < length; ++i) {
        unsigned char c = id[i];
        if (c == '"' || c == '\\') { *p++ = '\\'; *p++ = (char)c; }
        else if (c < 32) { memcpy(p, "\\u00", 4); p += 4; *p++ = hex[c >> 4]; *p++ = hex[c & 15]; }
        else *p++ = (char)c;
    }
    if (strcmp(phase, "decode") == 0) {
        snprintf(p, (size_t)(mxray_context + sizeof(mxray_context) - p),
                 "\",\"phase\":\"decode\",\"token_position\":%llu,\"batch_size\":%zu,\"cache\":{\"cached_tokens\":%llu}}",
                 (unsigned long long)position, batch, (unsigned long long)cached);
    } else {
        // Prefix lookup and chunk position have not yet been resolved at admission.
        snprintf(p, (size_t)(mxray_context + sizeof(mxray_context) - p),
                 "\",\"phase\":\"prefill\",\"batch_size\":%zu}", batch);
    }
}
void mxray_request_speculation(int mtp, int drafter, int disabled,
                                uint64_t attempted, uint64_t accepted) {
    if (!mxray_request_enabled() || !mxray_context[0]) return;
    size_t n = strlen(mxray_context);
    snprintf(mxray_context + n - 1, sizeof(mxray_context) - n + 1,
             ",\"speculation\":{\"admitted_mtp\":%s,\"admitted_drafter\":%s,"
             "\"runtime_disabled\":%s,\"mtp_attempted_before_tick\":%llu,"
             "\"mtp_accepted_tokens_before_tick\":%llu}}",
             mtp ? "true" : "false", drafter ? "true" : "false", disabled ? "true" : "false",
             (unsigned long long)attempted, (unsigned long long)accepted);
}
void mxray_request_end(void) {
    if (!mxray_request_enabled() || !mxray_depth) return;
    --mxray_depth;
    if (mxray_depth < 16) memcpy(mxray_context, mxray_scopes[mxray_depth], sizeof(mxray_context));
    else mxray_context[0] = 0;
}
void mxray_request_bind(const void *object, int encoder) {
    if (!mxray_request_enabled()) return;
    mxray_event(encoder ? "request_context_encoder" : "request_context", object, NULL,
                mxray_request_current(), NULL, 0);
}
#endif

#ifdef __cplusplus
#include <string>
#include <cstdlib>
class mxray_request_worker_scope {
    std::string previous_;
    bool enabled_;
public:
    explicit mxray_request_worker_scope(const std::string& context)
        : enabled_(std::getenv("METAL_XRAY_CAPTURE_LIBRARY") != nullptr) {
        if (!enabled_) return;
        previous_ = mxray_request_current();
        mxray_request_set(context.c_str());
    }
    ~mxray_request_worker_scope() {
        if (enabled_) mxray_request_set(previous_.c_str());
    }
    mxray_request_worker_scope(const mxray_request_worker_scope&) = delete;
    mxray_request_worker_scope& operator=(const mxray_request_worker_scope&) = delete;
};
#endif
