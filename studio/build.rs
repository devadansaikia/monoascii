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
        build.define("_CRT_SECURE_NO_WARNINGS", None);
    } else {
        build.flag("-std=c99");
        build.flag("-O3");
        build.flag_if_supported("-ftree-vectorize");
        build.flag_if_supported("-fno-math-errno");
        build.flag_if_supported("-ffp-contract=fast");
        if target_os != "windows" {
            build.define("_POSIX_C_SOURCE", Some("200809L"));
        }
        if target_os == "macos" {
            build.define("_DARWIN_C_SOURCE", None);
        }
    }

    // Fontconfig is only required on Linux; macOS and Windows use direct OS font dir scans.
    let mut libs = vec!["freetype2", "libpng", "libjpeg", "libwebp"];
    if target_os == "linux" {
        build.define("MA_HAS_FONTCONFIG", Some("1"));
        libs.push("fontconfig");
    }

    let pkg_config_bin = ["pkg-config", "pkgconf"]
        .into_iter()
        .find(|bin| Command::new(bin).arg("--version").output().map(|o| o.status.success()).unwrap_or(false));

    let mut pkg_cflags_ok = false;
    if let Some(pc) = pkg_config_bin
        && let Ok(output) = Command::new(pc).arg("--cflags").args(&libs).output()
        && output.status.success()
    {
        pkg_cflags_ok = true;
        for token in String::from_utf8_lossy(&output.stdout).split_whitespace() {
            if let Some(inc) = token.strip_prefix("-I").or_else(|| token.strip_prefix("/I")) {
                build.include(inc);
            } else if let Some(def) = token.strip_prefix("-D").or_else(|| token.strip_prefix("/D")) {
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
    } else if target_env == "msvc" {
        if let Ok(vcpkg_root) = std::env::var("VCPKG_ROOT") {
            let base = PathBuf::from(vcpkg_root)
                .join("installed")
                .join("x64-windows-static-md")
                .join("include");
            if base.is_dir() {
                build.include(&base);
                for sub in ["freetype2", "libpng16", "webp"] {
                    let s = base.join(sub);
                    if s.is_dir() {
                        build.include(s);
                    }
                }
            }
        }
    }

    build.compile("monoascii");

    let mut pkg_libs_ok = false;
    let mut pkg_args = vec!["--libs"];
    if target_env == "msvc" {
        pkg_args.push("--static");
    }
    if let Some(pc) = pkg_config_bin
        && let Ok(output) = Command::new(pc).args(&pkg_args).args(&libs).output()
        && output.status.success()
    {
        pkg_libs_ok = true;
        for token in String::from_utf8_lossy(&output.stdout).split_whitespace() {
            if let Some(dir) = token.strip_prefix("-L").or_else(|| token.strip_prefix("/LIBPATH:")) {
                println!("cargo:rustc-link-search=native={dir}");
            } else if let Some(lib) = token.strip_prefix("-l") {
                println!("cargo:rustc-link-lib={lib}");
            } else if let Some(lib) = token.strip_suffix(".lib") {
                println!("cargo:rustc-link-lib={lib}");
            }
        }
    }

    if !pkg_libs_ok {
        if target_os == "macos" {
            for dir in ["/opt/homebrew/lib", "/usr/local/lib"] {
                if PathBuf::from(dir).is_dir() {
                    println!("cargo:rustc-link-search=native={dir}");
                }
            }
            for lib in ["freetype", "png", "jpeg", "webp"] {
                println!("cargo:rustc-link-lib={lib}");
            }
        } else if target_env == "msvc" {
            if let Ok(vcpkg_root) = std::env::var("VCPKG_ROOT") {
                let lib_dir = PathBuf::from(vcpkg_root)
                    .join("installed")
                    .join("x64-windows-static-md")
                    .join("lib");
                if lib_dir.is_dir() {
                    println!("cargo:rustc-link-search=native={}", lib_dir.display());
                }
            }
            for lib in ["freetype", "libpng16", "jpeg", "libwebp", "libsharpyuv", "zlib"] {
                println!("cargo:rustc-link-lib={lib}");
            }
        }
    }
    let _ = pkg_cflags_ok;

    if target_env != "msvc" {
        println!("cargo:rustc-link-lib=z");
    }
    if target_os == "windows" {
        println!("cargo:rustc-link-lib=user32");
    } else {
        println!("cargo:rustc-link-lib=m");
        println!("cargo:rustc-link-lib=pthread");
    }
}
