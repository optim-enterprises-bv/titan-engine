//! Links the REAL mistral.rs v0.9.4 DFlash host launchers + nvcc kernels (ref/libref_dflash.a, built by
//! ref/nvcc_ref.sh with mistralrs-core/build.rs's flags, every C launcher renamed ref_<name>) so the gate can call
//! each launcher from C and from Rust on identical inputs.
fn main() {
    let dir = format!("{}/ref", env!("CARGO_MANIFEST_DIR"));
    println!("cargo:rustc-link-search=native={dir}");
    println!("cargo:rustc-link-lib=static=ref_dflash");
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rerun-if-changed={dir}/libref_dflash.a");
}
