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
        embed_windows_icon(root_dir);
    } else {
        println!("cargo:rustc-link-lib=m");
        println!("cargo:rustc-link-lib=pthread");
    }
}

fn embed_windows_icon(root_dir: &std::path::Path) {
    let icon_path = root_dir.join("assets").join("icon.ico");
    println!("cargo:rerun-if-changed={}", icon_path.display());
    if !icon_path.is_file() {
        println!("cargo:warning=assets/icon.ico not found; building without embedded Windows icon");
        return;
    }

    let out_dir = match std::env::var_os("OUT_DIR") {
        Some(v) => PathBuf::from(v),
        None => return,
    };
    let rc_path = out_dir.join("monoascii_studio.rc");
    let res_path = out_dir.join("monoascii_studio.res");

    let pkg_ver = std::env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.1.0".to_string());
    let mut parts = pkg_ver.split('.').map(|s| s.parse::<u32>().unwrap_or(0));
    let v_maj = parts.next().unwrap_or(0);
    let v_min = parts.next().unwrap_or(1);
    let v_pat = parts.next().unwrap_or(0);

    // Forward slashes are accepted cleanly by rc.exe and avoid backslash escaping pitfalls.
    let icon_rc = icon_path.display().to_string().replace('\\', "/");
    let rc_content = format!(
        "1 ICON \"{icon_rc}\"\n\
1 VERSIONINFO\n\
FILEVERSION {v_maj},{v_min},{v_pat},0\n\
PRODUCTVERSION {v_maj},{v_min},{v_pat},0\n\
FILEOS 0x40004\n\
FILETYPE 0x1\n\
BEGIN\n\
  BLOCK \"StringFileInfo\"\n\
  BEGIN\n\
    BLOCK \"040904B0\"\n\
    BEGIN\n\
      VALUE \"FileDescription\", \"MonoASCII Studio\"\n\
      VALUE \"InternalName\", \"monoascii-studio\"\n\
      VALUE \"OriginalFilename\", \"monoascii-studio.exe\"\n\
      VALUE \"ProductName\", \"MonoASCII Studio\"\n\
      VALUE \"ProductVersion\", \"{pkg_ver}\"\n\
    END\n\
  END\n\
  BLOCK \"VarFileInfo\"\n\
  BEGIN\n\
    VALUE \"Translation\", 0x0409, 1200\n\
  END\n\
END\n"
    );

    if let Err(err) = std::fs::write(&rc_path, rc_content) {
        println!("cargo:warning=failed to write Windows resource script: {err}");
        return;
    }

    match Command::new("rc.exe")
        .arg("/nologo")
        .arg(format!("/fo{}", res_path.display()))
        .arg(&rc_path)
        .output()
    {
        Ok(out) if out.status.success() && res_path.is_file() => {
            println!("cargo:rustc-link-arg={}", res_path.display());
        }
        Ok(out) => {
            let msg = String::from_utf8_lossy(&out.stderr);
            println!("cargo:warning=rc.exe failed to compile Windows icon resource: {msg}");
        }
        Err(err) => {
            println!("cargo:warning=rc.exe not found ({err}); building without embedded Windows icon");
        }
    }
}
