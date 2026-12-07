#ifndef METAL_XRAY_CAPTURE_COOLER_H
#define METAL_XRAY_CAPTURE_COOLER_H
/* Include capture_hook.h first; define MXRAY_COOLER_API empty for the C shim. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef MXRAY_COOLER_API
#define MXRAY_COOLER_API static inline
#endif

MXRAY_COOLER_API int mxray_cooler_enabled(void) {
    return getenv("METAL_XRAY_CAPTURE_LIBRARY") != NULL;
}

MXRAY_COOLER_API void mxray_cooler_unsupported(const void *encoder, const char *reason_json) {
    mxray_event("unsupported", encoder, NULL, reason_json, NULL, 0);
}

typedef struct {
    char *text;
    size_t used;
    size_t capacity;
} mxray_cooler_json;

static inline void mxray_cooler_append(mxray_cooler_json *j, const char *s) {
    size_t n = strlen(s);
    if (n >= j->capacity - j->used) abort();
    memcpy(j->text + j->used, s, n + 1);
    j->used += n;
}

static inline void mxray_cooler_quote(mxray_cooler_json *j, const char *s) {
    static const char digits[] = "0123456789abcdef";
    mxray_cooler_append(j, "\"");
    for (; *s; ++s) {
        unsigned char c = (unsigned char)*s;
        char escaped[7] = {0};
        if (c == '"' || c == '\\') {
            escaped[0] = '\\'; escaped[1] = (char)c;
        } else if (c < 32) {
            memcpy(escaped, "\\u00", 4);
            escaped[4] = digits[c >> 4]; escaped[5] = digits[c & 15];
        } else {
            escaped[0] = (char)c;
        }
        mxray_cooler_append(j, escaped);
    }
    mxray_cooler_append(j, "\"");
}

static inline mxray_cooler_json mxray_cooler_json_new(const char *name, size_t constants) {
    size_t n = strlen(name);
    if (n > (SIZE_MAX - 128) / 6 || constants > (SIZE_MAX - 128 - n * 6) / 128) abort();
    mxray_cooler_json j = {NULL, 0, n * 6 + constants * 128 + 128};
    j.text = (char *)malloc(j.capacity);
    if (!j.text) abort();
    j.text[0] = 0;
    return j;
}

MXRAY_COOLER_API void mxray_cooler_library(const void *library, const char *path) {
    if (!mxray_cooler_enabled()) return;
    char *absolute = realpath(path, NULL);
    if (!absolute) {
        mxray_cooler_unsupported(NULL, "{\"reason\":\"Cooler metallib path cannot be resolved\"}");
        return;
    }
    mxray_cooler_json j = mxray_cooler_json_new(absolute, 0);
    mxray_cooler_append(&j, "{\"path\":");
    mxray_cooler_quote(&j, absolute);
    mxray_cooler_append(&j, "}");
    mxray_event("library_file", library, NULL, j.text, NULL, 0);
    free(j.text);
    free(absolute);
}

MXRAY_COOLER_API mxray_cooler_json mxray_cooler_pipeline_begin(const char *name, size_t constants) {
    mxray_cooler_json j = mxray_cooler_json_new(name, constants);
    mxray_cooler_append(&j, "{\"function\":");
    mxray_cooler_quote(&j, name);
    mxray_cooler_append(&j, ",\"constants\":[");
    return j;
}

MXRAY_COOLER_API void mxray_cooler_constant(mxray_cooler_json *j, size_t index, unsigned type,
                                         const void *value, size_t size) {
    static const char digits[] = "0123456789abcdef";
    const unsigned char *bytes = (const unsigned char *)value;
    char prefix[96];
    if (size != 1 && size != 4) abort();
    snprintf(prefix, sizeof(prefix), "%s{\"index\":%zu,\"type\":%u,\"hex\":\"",
             j->text[j->used - 1] == '[' ? "" : ",", index, type);
    mxray_cooler_append(j, prefix);
    for (size_t i = 0; i < size; ++i) {
        char hex[3] = {digits[bytes[i] >> 4], digits[bytes[i] & 15], 0};
        mxray_cooler_append(j, hex);
    }
    mxray_cooler_append(j, "\"}");
}

MXRAY_COOLER_API void mxray_cooler_pipeline_end(mxray_cooler_json *j, const void *pipeline, const void *library) {
    mxray_cooler_append(j, "]}");
    mxray_event("pipeline", pipeline, library, j->text, NULL, 0);
    free(j->text);
}

MXRAY_COOLER_API void mxray_cooler_buffer(const void *encoder, const void *buffer, size_t offset, size_t index) {
    if (!mxray_cooler_enabled()) return;
    char json[128];
    snprintf(json, sizeof(json), "{\"index\":%zu,\"offset\":%zu}", index, offset);
    mxray_event("set_buffer", encoder, buffer, json, NULL, 0);
}

MXRAY_COOLER_API void mxray_cooler_bytes(const void *encoder, const void *bytes, size_t length, size_t index) {
    if (!mxray_cooler_enabled()) return;
    char json[64];
    snprintf(json, sizeof(json), "{\"index\":%zu}", index);
    mxray_event("set_bytes", encoder, NULL, json, bytes, length);
}

MXRAY_COOLER_API void mxray_cooler_threadgroup(const void *encoder, size_t length, size_t index) {
    if (!mxray_cooler_enabled()) return;
    char json[128];
    snprintf(json, sizeof(json), "{\"index\":%zu,\"length\":%zu}", index, length);
    mxray_event("set_threadgroup", encoder, NULL, json, NULL, 0);
}

MXRAY_COOLER_API void mxray_cooler_dispatch(const void *encoder, const char *kind,
                                         size_t gx, size_t gy, size_t gz,
                                         size_t tx, size_t ty, size_t tz) {
    if (!mxray_cooler_enabled()) return;
    char json[256];
    snprintf(json, sizeof(json), "{\"kind\":\"%s\",\"grid\":[%zu,%zu,%zu],\"threads\":[%zu,%zu,%zu]}",
             kind, gx, gy, gz, tx, ty, tz);
    mxray_event("dispatch_begin", encoder, NULL, json, NULL, 0);
}
#endif
