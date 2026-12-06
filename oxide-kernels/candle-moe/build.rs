//! Links candle's real MoE C launchers (libmoe.a, nvcc -O3 sm_120a) into the gate binary.
fn main() {
    let refs = concat!(env!("CARGO_MANIFEST_DIR"), "/../reference");
    let reference = format!("{refs}/candle-ffi");
    println!("cargo:rustc-link-search=native={reference}");
    println!("cargo:rustc-link-lib=static=moe");
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rerun-if-changed={reference}/libmoe.a");
    println!("cargo:rerun-if-changed=build.rs");
}
