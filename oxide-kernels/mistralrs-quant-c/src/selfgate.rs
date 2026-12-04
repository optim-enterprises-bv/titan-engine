//! Grouped plain matvecs (`mmvq_gguf_<q>_<d>_g4_cuda<n>`) against the plain ones (`_plain_cuda<n>`, gated bit-exact
//! against the nvcc reference by gate.rs) in the same PTX: every byte of the output buffer has to match, including the
//! untouched padding.
use kdiff::{Arg, Harness, Rng, Tally};

const FMTS: [(&str, usize, usize); 10] = [
    ("q4_0", 32, 18), ("q4_1", 32, 20), ("q5_0", 32, 22), ("q5_1", 32, 24), ("q8_0", 32, 34),
    ("q2_k", 256, 84), ("q3_k", 256, 110), ("q4_k", 256, 144), ("q5_k", 256, 176), ("q6_k", 256, 210),
];
const DSTS: [(&str, usize); 3] = [("bf16", 2), ("f16", 2), ("f32", 4)];
const GROUP_ROWS: usize = 4;
const GROUP_WARPS: u32 = 4;
const Q8_1_BYTES: usize = 36;

/// Random bytes with bit 14 of every 16-bit word cleared: every f16 scale is finite (below 2).
fn finite16(r: &mut Rng, n: usize) -> Vec<u8> {
    let mut b = r.bytes(n.div_ceil(2) * 2);
    for w in b.chunks_mut(2) {
        w[1] &= 0xBF;
    }
    b.truncate(n);
    b
}

pub fn run() -> i32 {
    let ptx = concat!(env!("CARGO_MANIFEST_DIR"), "/mistralrs_quant_c.ptx");
    let h = Harness::new(ptx, ptx);
    let mut t = Tally::default();
    let mut r = Rng(0x6A09_E667);
    for &(q, qk, bs) in &FMTS {
        for &(d, es) in &DSTS {
            for n in 2..=8usize {
                // (blocks per row, rows, extra y stride, extra dst stride)
                for &(bpr, nrows, ey, ed) in &[(3usize, 1usize, 0usize, 0usize), (5, 3, 2, 1), (9, 13, 0, 3), (17, 45, 5, 0), (2, 131, 1, 2), (20, 1025, 0, 0)] {
                    if nrows > 200 && !(n == 2 || n == 5 || n == 8) {
                        continue;
                    }
                    let ncols = bpr * qk;
                    let scy = ncols / 32 + ey;
                    let scd = nrows + ed;
                    let w = finite16(&mut r, (nrows + 1) * bpr * bs);
                    let y = finite16(&mut r, ((n - 1) * scy + ncols / 32 + 1) * Q8_1_BYTES);
                    let dst = r.bytes(((n - 1) * scd + nrows + GROUP_ROWS) * es);
                    let bufs = [w, y, dst];
                    let args = [Arg::Buf(0), Arg::Buf(1), Arg::Buf(2), Arg::I32(ncols as i32), Arg::I32(nrows as i32), Arg::I32(scy as i32), Arg::I32(scd as i32)];
                    let nw = if n <= 4 { 4 } else { 2 };
                    let a = h.launch_out(true, &format!("mmvq_gguf_{q}_{d}_plain_cuda{n}"), (nrows.div_ceil(2) as u32, 1, 1), (32, nw, 1), &args, &bufs, 2);
                    let groups = nrows.div_ceil(GROUP_ROWS) as u32;
                    let gname = format!("mmvq_gguf_{q}_{d}_g{GROUP_ROWS}_cuda{n}");
                    let b = h.launch_out(true, &gname, (groups.div_ceil(GROUP_WARPS), 1, 1), (32, GROUP_WARPS, 1), &args, &bufs, 2);
                    let diff: Vec<usize> = (0..a.len()).filter(|&i| a[i] != b[i]).collect();
                    t.record(
                        &format!("{gname} ncols={ncols} nrows={nrows} scy={scy} scd={scd}"),
                        &kdiff::Diff { bytes: a.len(), differing: diff.len(), first: diff.first().map(|&i| (2, i, a[i], b[i])) },
                    );
                }
            }
        }
    }
    if t.finish("mistralrs-quant-c grouped vs plain") { 0 } else { 1 }
}
