#!/bin/bash
# Copy the gated kernel into the mistral.rs tree that embeds it (mistralrs-core/src/titan_inkling.rs).
set -e
here=$(dirname "$(readlink -f "$0")")
dst=$here/../../mistral.rs/mistralrs-core/src/ink_attn_rows_oxide.ptx
cp "$here/ink_attn_rows.ptx" "$dst"
/usr/local/cuda/bin/ptxas -arch=sm_120a -O3 "$dst" -o /dev/null
echo "$dst: $(grep -c '^.visible .entry\|^\.entry' "$dst") entries, ptxas ok"
