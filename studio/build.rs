use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let root_dir = manifest_dir
        .parent()
        .expect("studio/ must sit inside monoascii repo");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    let mut c_files = vec![
        "src/image_io.c",
        "src/font.c",
        "src/preprocess.c",
        "src/engine.c",
        "src/palette.c",
        "src/workers.c",
    ];
    // video.c uses POSIX fork/pipe/fcntl and is only needed by the CLI binary.
    if target_os != "windows" {
        c_files.push("src/video.c");
    }

    let mut build = cc::Build::new();
    build.include(root_dir.join("include"));
    build.warnings(false);

    for rel in &c_files {
        let path = root_dir.join(rel);
        println!("cargo:rerun-if-changed={}", path.display());
        build.file(path);
    }
    for hdr in ["include/monoascii.h", "include/ma_internal.h"] {
        println!("cargo:rerun-if-changed={}", root_dir.join(hdr).display());
    }

    if target_env == "msvc" {
        build.flag_if_supported("/std:c11");
        build.flag_if_supported("/O2");
    } else {
        build.flag("-std=c99");
        build.flag("-O3");
        build.flag_if_supported("-ftree-vectorize");
        build.flag_if_supported("-fno-math-errno");
        build.flag_if_supported("-ffp-contract=fast");
        if target_os != "windows" {
            build.define("_POSIX_C_SOURCE", Some("200809L"));
        }
    }

    // Resolve system C library include/link flags via pkg-config when available.
    let libs = ["freetype2", "fontconfig", "libpng", "libjpeg", "libwebp"];
    if let Ok(output) = Command::new("pkg-config")
        .arg("--cflags")
        .args(libs)
        .output()
        && output.status.success()
    {
        for token in String::from_utf8_lossy(&output.stdout).split_whitespace() {
            if let Some(inc) = token.strip_prefix("-I") {
                build.include(inc);
            } else if let Some(def) = token.strip_prefix("-D") {
                if let Some((k, v)) = def.split_once('=') {
                    build.define(k, Some(v));
                } else {
                    build.define(def, None);
                }
            }
        }
    } else if target_os == "macos" {
        for base in ["/opt/homebrew/include", "/usr/local/include"] {
            let p = PathBuf::from(base);
            if p.is_dir() {
                build.include(&p);
                let ft = p.join("freetype2");
                if ft.is_dir() {
                    build.include(ft);
                }
            }
        }
    }

    build.compile("monoascii");

    if let Ok(output) = Command::new("pkg-config")
        .arg("--libs")
        .args(libs)
        .output()
        && output.status.success()
    {
        for token in String::from_utf8_lossy(&output.stdout).split_whitespace() {
            if let Some(dir) = token.strip_prefix("-L") {
                println!("cargo:rustc-link-search=native={dir}");
            } else if let Some(lib) = token.strip_prefix("-l") {
                println!("cargo:rustc-link-lib={lib}");
            }
        }
    } else if target_os == "macos" {
        for dir in ["/opt/homebrew/lib", "/usr/local/lib"] {
            if PathBuf::from(dir).is_dir() {
                println!("cargo:rustc-link-search=native={dir}");
            }
        }
        for lib in ["freetype", "fontconfig", "png", "jpeg", "webp"] {
            println!("cargo:rustc-link-lib={lib}");
        }
    }

    println!("cargo:rustc-link-lib=z");
    if target_os != "windows" {
        println!("cargo:rustc-link-lib=m");
        println!("cargo:rustc-link-lib=pthread");
    }
}
