# basalt_nvfp4_experts_gguf.py SRC_SHARD1 BASALT_PACK OUT_SHARD1 (PYTHONPATH=llama.cpp/gguf-py)
# Shard 1 of the UD-Q3_K_XL GGUF with every routed expert replaced by the Basalt pack's calibrated NVFP4 (ggml type 40)
# experts, plus blk.N.ffn_{gate,up,down}_exps.scale F32 [n_expert] (each expert's FP32 tensor scale, applied by titan).
# Shard 2 (the PLE table) is reused unchanged; split.tensors.count is raised by the added scale tensors.
import struct, sys
import numpy as np
import gguf

src, pack, out = sys.argv[1:4]
PROJ = (("gate", 512, 2048), ("up", 512, 2048), ("down", 2048, 512))
NV = gguf.GGMLQuantizationType.NVFP4

f = open(pack, "rb")
hdr = f.read(64)
magic, ver, nsec = struct.unpack("<8sII", hdr[:16])
assert magic == b"BASALTMF" and ver == 2, (magic, ver)
sec = {}
for _ in range(nsec):
    e = f.read(128)
    sec[e[:64].rstrip(b"\0").decode()] = struct.unpack("<QQ", e[64:80])
f.seek(sec["experts.layout"][0])
lines = f.read(sec["experts.layout"][1]).decode().splitlines()
layout = {}
for ln in lines:
    if ln.startswith("#") or not ln.strip():
        continue
    l, gu, d, off, blob = map(int, ln.split())
    assert gu == 40 and d == 40, ln
    layout[l] = (off, blob)
pk = np.memmap(pack, dtype=np.uint8, mode="r")
base = sec["experts"][0]

r = gguf.GGUFReader(src)
arch = r.fields[gguf.Keys.General.ARCHITECTURE].contents()
n_expert = None
w = gguf.GGUFWriter(out, arch=arch, use_temp_file=False)
for field in r.fields.values():
    if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
        continue
    vt = field.types[0]
    st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    val = field.contents()
    if field.name.endswith(".expert_count"):
        n_expert = int(val)
    if field.name == "split.tensors.count":
        val = int(val) + 3 * len(layout)
    w.add_key_value(field.name, val, vt, sub_type=st)
assert n_expert == 256, n_expert


def expert_view(l, j, rows, cols):
    off, blob = layout[l]
    pb = rows * cols // 64 * 36
    v = pk[base + off: base + off + n_expert * blob].reshape(n_expert, blob)
    return v[:, j * pb:(j + 1) * pb].reshape(n_expert, rows, cols // 64 * 36)


def scales(l, j):
    off, blob = layout[l]
    v = pk[base + off: base + off + n_expert * blob].reshape(n_expert, blob)[:, blob - 16: blob]
    s = np.ascontiguousarray(v).view("<f4")[:, j].copy()
    assert np.isfinite(s).all() and (s > 0).all()
    return s


plan = []
for t in r.tensors:
    name = t.name
    hit = None
    if name.startswith("blk.") and "_exps.weight" in name:
        l = int(name.split(".")[1])
        for j, (p, rows, cols) in enumerate(PROJ):
            if name == f"blk.{l}.ffn_{p}_exps.weight":
                hit = (l, j, rows, cols)
    if hit and hit[0] in layout:
        l, j, rows, cols = hit
        nb = n_expert * rows * cols // 64 * 36
        w.add_tensor_info(name, (n_expert, rows, cols // 64 * 36), np.dtype(np.uint8), nb, NV)
        plan.append(("nv", name, hit))
        sname = name.replace(".weight", ".scale")
        w.add_tensor_info(sname, (n_expert,), np.dtype(np.float32), n_expert * 4, gguf.GGMLQuantizationType.F32)
        plan.append(("sc", sname, hit))
    else:
        w.add_tensor_info(name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
        plan.append(("cp", name, t))

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()
done = 0
for kind, name, x in plan:
    if kind == "cp":
        w.write_tensor_data(x.data, tensor_endianess=r.endianess)
    elif kind == "nv":
        w.write_tensor_data(np.ascontiguousarray(expert_view(*x)))
        done += 1
        print(f"\r{name} ({done}/{3 * len(layout)})", end="", flush=True)
    else:
        w.write_tensor_data(scales(x[0], x[1]))
w.close()
print("\nwrote", out)
