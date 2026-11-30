#!/usr/bin/env bash
# Prepare native libs for the Exynos 2400 (E9945) NPU build:
#  - libLiteRt.so from com.google.ai.edge.litert:litert:2.4.0, XNNPACK thread count pinned to 6
#    (0x3c4024: `ldr w0,[x19,#0xc8]` -> `mov w0,#6`)
#  - libLiteRtDispatch_Samsung.so is committed in app/src/main/jniLibs (built from
#    google-ai-edge/LiteRT + E9945 patch; opens ENN models by fd instead of FromMemory)
set -euo pipefail
OUT=app/src/main/jniLibs/arm64-v8a
mkdir -p "$OUT"
tmp=$(mktemp -d)
curl -fsSL -o "$tmp/litert.aar" https://dl.google.com/android/maven2/com/google/ai/edge/litert/litert/2.4.0/litert-2.4.0.aar
unzip -q -o "$tmp/litert.aar" 'jni/arm64-v8a/libLiteRt.so' -d "$tmp"
python3 - "$tmp/jni/arm64-v8a/libLiteRt.so" "$OUT/libLiteRt.so" <<'PY'
import struct, sys
src, dst = sys.argv[1], sys.argv[2]
b = bytearray(open(src, "rb").read()); off = 0x3c4024
cur = struct.unpack_from("<I", b, off)[0]
assert cur in (0xb940ca60, 0x528000c0), hex(cur)
struct.pack_into("<I", b, off, 0x528000c0)
open(dst, "wb").write(b); print("patched libLiteRt.so", hex(cur), "-> 0x528000c0")
PY
ls -la "$OUT"
