use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let root_dir = manifest_dir.parent().expect("studio/ must sit inside monoascii repo");

    // Rebuild libmonoascii.a whenever C engine sources or headers change.
    println!("cargo:rerun-if-changed={}", root_dir.join("Makefile").display());
    for sub in ["src", "include"] {
        let dir = root_dir.join(sub);
        println!("cargo:rerun-if-changed={}", dir.display());
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if matches!(p.extension().and_then(|e| e.to_str()), Some("c" | "h")) {
                    // main.c is only for the CLI binary, not libmonoascii.a
                    if p.file_name().and_then(|n| n.to_str()) != Some("main.c") {
                        println!("cargo:rerun-if-changed={}", p.display());
                    }
                }
            }
        }
    }

    let status = Command::new("make")
        .current_dir(root_dir)
        .arg("libmonoascii.a")
        .status()
        .expect("failed to invoke `make libmonoascii.a`");
    assert!(status.success(), "make libmonoascii.a failed");

    println!("cargo:rustc-link-search=native={}", root_dir.display());
    println!("cargo:rustc-link-lib=static=monoascii");

    // Resolve system library link flags via pkg-config to match root Makefile.
    let libs = ["freetype2", "fontconfig", "libpng", "libjpeg", "libwebp"];
    let output = Command::new("pkg-config")
        .arg("--libs")
        .args(libs)
        .output()
        .expect("failed to run pkg-config");
    assert!(
        output.status.success(),
        "pkg-config failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    for token in stdout.split_whitespace() {
        if let Some(dir) = token.strip_prefix("-L") {
            println!("cargo:rustc-link-search=native={dir}");
        } else if let Some(lib) = token.strip_prefix("-l") {
            println!("cargo:rustc-link-lib={lib}");
        }
    }
    println!("cargo:rustc-link-lib=z");
    println!("cargo:rustc-link-lib=m");
    println!("cargo:rustc-link-lib=pthread");
}
