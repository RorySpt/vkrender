#!/usr/bin/env python3
"""Generates a UV-sphere glTF 2.0 binary asset (sphere.glb) with an embedded
procedural base-color texture. Self-contained so the demo needs no downloaded
assets; the .glb is committed to third_party/assets/ and loaded by the engine
through the real cgltf pipeline."""

import json
import math
import struct
import sys
from io import BytesIO

from PIL import Image

SEGMENTS = 48
RINGS = 24


def build_sphere():
    """Returns (positions, normals, uvs, indices)."""
    positions, normals, uvs = [], [], []
    for r in range(RINGS + 1):
        theta = math.pi * r / RINGS
        for s in range(SEGMENTS + 1):
            phi = 2.0 * math.pi * s / SEGMENTS
            x = math.sin(theta) * math.cos(phi)
            y = math.cos(theta)
            z = math.sin(theta) * math.sin(phi)
            positions.append((x, y, z))
            normals.append((x, y, z))
            uvs.append((s / SEGMENTS, 1.0 - r / RINGS))
    indices = []
    for r in range(RINGS):
        for s in range(SEGMENTS):
            a = r * (SEGMENTS + 1) + s
            b = a + SEGMENTS + 1
            indices += [a, b, a + 1, a + 1, b, b + 1]
    return positions, normals, uvs, indices


def make_texture(size=256):
    """Procedural 'planet' base color: latitudinal bands + deterministic noise."""
    def h32(x, y):
        n = (x * 374761393 + y * 668265263) & 0xFFFFFFFF
        n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
        return (n & 0xFFFFFF) / 16777216.0

    img = Image.new("RGB", (size, size))
    px = img.load()
    for y in range(size):
        for x in range(size):
            band = ((y + 32) // 48) % 2 == 0
            c = [0.35, 0.55, 0.75] if band else [0.15, 0.25, 0.45]
            n = h32(x // 8, y // 8)
            c = [v * (0.75 + 0.5 * n) for v in c]
            px[x, y] = (int(min(1.0, c[0]) * 255), int(min(1.0, c[1]) * 255),
                        int(min(1.0, c[2]) * 255))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def align4(n):
    return (n + 3) & ~3


def main():
    positions, normals, uvs, indices = build_sphere()
    vcount = len(positions)
    icount = len(indices)

    pos_b = struct.pack(f"<{vcount * 3}f", *[v for p in positions for v in p])
    nrm_b = struct.pack(f"<{vcount * 3}f", *[v for n in normals for v in n])
    uv_b = struct.pack(f"<{vcount * 2}f", *[v for u in uvs for v in u])
    idx_b = struct.pack(f"<{icount}H", *indices)
    img_b = make_texture()

    # Buffer views (4-byte aligned offsets) then the image.
    off = 0
    views = []
    for name, data in (("pos", pos_b), ("nrm", nrm_b), ("uv", uv_b), ("idx", idx_b)):
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(data),
                      "target": 34962 if name != "idx" else 34963})
        off = align4(off + len(data))
    img_view = {"buffer": 0, "byteOffset": off, "byteLength": len(img_b)}
    views.append(img_view)
    bin_size = align4(off + len(img_b))

    gltf = {
        "asset": {"version": "2.0", "generator": "vkengine-asset-gen"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
            "indices": 3,
            "material": 0,
        }]}],
        "materials": [{"pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0},
            "metallicFactor": 0.0,
            "roughnessFactor": 0.85,
        }}],
        "textures": [{"sampler": 0, "source": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "images": [{"bufferView": 4, "mimeType": "image/png"}],
        "buffers": [{"byteLength": bin_size}],
        "bufferViews": views,
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": vcount, "type": "VEC3",
             "min": [-1, -1, -1], "max": [1, 1, 1]},
            {"bufferView": 1, "componentType": 5126, "count": vcount, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": vcount, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123, "count": icount, "type": "SCALAR"},
        ],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * (align4(len(json_bytes)) - len(json_bytes))

    bin_chunk = pos_b + b"\0" * (align4(len(pos_b)) - len(pos_b)) + \
                nrm_b + b"\0" * (align4(len(nrm_b)) - len(nrm_b)) + \
                uv_b + b"\0" * (align4(len(uv_b)) - len(uv_b)) + \
                idx_b + b"\0" * (align4(len(idx_b)) - len(idx_b)) + \
                img_b + b"\0" * (bin_size - (off + len(img_b)))

    total = 12 + 8 + len(json_bytes) + 8 + len(bin_chunk)
    header = struct.pack("<4sII", b"glTF", 2, total)
    json_chunk = struct.pack("<I4s", len(json_bytes), b"JSON") + json_bytes
    bin_chunk_full = struct.pack("<I4s", len(bin_chunk), b"BIN\0") + bin_chunk

    out = sys.argv[1] if len(sys.argv) > 1 else "sphere.glb"
    with open(out, "wb") as f:
        f.write(header + json_chunk + bin_chunk_full)
    print(f"wrote {out}: {total} bytes, {vcount} verts, {icount} indices, img {len(img_b)}B")


if __name__ == "__main__":
    main()
