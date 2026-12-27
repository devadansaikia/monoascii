# Builds the standalone monoascii.exe CLI on Windows using MSVC (cl.exe) and
# static vcpkg dependencies (x64-windows-static-md), without Fontconfig.
# Must be run from a Visual Studio Developer shell (e.g. ilammy/msvc-dev-cmd).
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot
try {
    New-Item -ItemType Directory -Force -Path "build" | Out-Null

    $cl = Get-Command "cl.exe" -ErrorAction SilentlyContinue
    if (-not $cl) {
        throw "cl.exe not found on PATH. Run this script inside an MSVC Developer PowerShell."
    }

    $pc = Get-Command "pkgconf" -ErrorAction SilentlyContinue
    if (-not $pc) {
        $pc = Get-Command "pkg-config" -ErrorAction SilentlyContinue
    }
    if (-not $pc) {
        throw "Neither pkgconf nor pkg-config was found on PATH."
    }

    $pkgs = @("freetype2", "libpng", "libjpeg", "libwebp", "zlib")
    $cflagsRaw = & $pc.Source --static --cflags @pkgs
    if ($LASTEXITCODE -ne 0) {
        throw "pkgconf --static --cflags failed (exit $LASTEXITCODE). Check PKG_CONFIG_PATH."
    }
    $libsRaw = & $pc.Source --static --libs @pkgs
    if ($LASTEXITCODE -ne 0) {
        throw "pkgconf --static --libs failed (exit $LASTEXITCODE). Check PKG_CONFIG_PATH."
    }

    $cflags = @()
    foreach ($tok in (($cflagsRaw -join " ") -split "\s+")) {
        if (-not $tok) { continue }
        if ($tok.StartsWith("-I")) {
            $cflags += "/I$($tok.Substring(2))"
        } elseif ($tok.StartsWith("-D")) {
            $cflags += "/D$($tok.Substring(2))"
        } elseif ($tok.StartsWith("/I") -or $tok.StartsWith("/D")) {
            $cflags += $tok
        }
    }

    $libPaths = @()
    $libs = @()
    foreach ($tok in (($libsRaw -join " ") -split "\s+")) {
        if (-not $tok) { continue }
        if ($tok.StartsWith("-L")) {
            $libPaths += "/LIBPATH:$($tok.Substring(2))"
        } elseif ($tok.StartsWith("/LIBPATH:")) {
            $libPaths += $tok
        } elseif ($tok.StartsWith("-l")) {
            $name = $tok.Substring(2)
            if ($name.EndsWith(".lib")) {
                $libs += $name
            } else {
                $libs += "$name.lib"
            }
        } elseif ($tok.EndsWith(".lib")) {
            $libs += $tok
        }
    }

    # Ensure vcpkg lib dir is present when pkgconf omits -L.
    if ($env:VCPKG_ROOT) {
        $vcpkgLib = Join-Path $env:VCPKG_ROOT "installed\x64-windows-static-md\lib"
        if ((Test-Path $vcpkgLib) -and ($libPaths -notcontains "/LIBPATH:$vcpkgLib")) {
            $libPaths += "/LIBPATH:$vcpkgLib"
        }
    }

    # Exact CLI source set matching Makefile (no MA_HAS_FONTCONFIG on Windows).
    $sources = @(
        "src\image_io.c",
        "src\font.c",
        "src\preprocess.c",
        "src\engine.c",
        "src\palette.c",
        "src\workers.c",
        "src\video.c",
        "src\main.c"
    )

    $clArgs = @(
        "/nologo",
        "/std:c11",
        "/O2",
        "/MD",
        "/D_CRT_SECURE_NO_WARNINGS",
        "/Iinclude"
    ) + $cflags + @(
        "/Fobuild\",
        "/Febuild\monoascii.exe"
    ) + $sources + @(
        "/link"
    ) + $libPaths + $libs + @(
        "user32.lib"
    )

    Write-Host "Building build\monoascii.exe with cl.exe..."
    & $cl.Source @clArgs
    if ($LASTEXITCODE -ne 0) {
        throw "cl.exe failed with exit code $LASTEXITCODE"
    }

    Write-Host "Smoke testing build\monoascii.exe --version..."
    & ".\build\monoascii.exe" --version
    if ($LASTEXITCODE -ne 0) {
        throw "monoascii.exe --version failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}
