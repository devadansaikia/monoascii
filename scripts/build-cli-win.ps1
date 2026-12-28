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

    # Derive version from studio/Cargo.toml so monoascii.exe and monoascii-studio.exe stay aligned.
    $version = "0.1.0"
    $cargoToml = Join-Path $RepoRoot "studio\Cargo.toml"
    if (Test-Path $cargoToml) {
        $match = Select-String -Path $cargoToml -Pattern '^\s*version\s*=\s*"([^"]+)"' | Select-Object -First 1
        if ($match) {
            $version = $match.Matches[0].Groups[1].Value
        }
    }
    $verParts = $version.Split('.')
    $vMaj = if ($verParts.Length -ge 1) { [int]$verParts[0] } else { 0 }
    $vMin = if ($verParts.Length -ge 2) { [int]$verParts[1] } else { 1 }
    $vPat = if ($verParts.Length -ge 3) { [int]($verParts[2] -replace '[^0-9].*$', '') } else { 0 }

    $resArgs = @()
    $rcExe = Get-Command "rc.exe" -ErrorAction SilentlyContinue
    if ($rcExe) {
        $rcPath = "build\monoascii.rc"
        $resPath = "build\monoascii.res"
        $rcContent = @"
1 VERSIONINFO
FILEVERSION $vMaj,$vMin,$vPat,0
PRODUCTVERSION $vMaj,$vMin,$vPat,0
FILEOS 0x40004
FILETYPE 0x1
BEGIN
  BLOCK "StringFileInfo"
  BEGIN
    BLOCK "040904B0"
    BEGIN
      VALUE "FileDescription", "MonoASCII CLI"
      VALUE "InternalName", "monoascii"
      VALUE "OriginalFilename", "monoascii.exe"
      VALUE "ProductName", "MonoASCII"
      VALUE "ProductVersion", "$version"
    END
  END
  BLOCK "VarFileInfo"
  BEGIN
    VALUE "Translation", 0x0409, 1200
  END
END
"@
        Set-Content -Path $rcPath -Value $rcContent -Encoding ASCII
        Write-Host "Compiling Windows version resource ($rcPath, version $version)..."
        & $rcExe.Source /nologo "/fo$resPath" $rcPath
        if ($LASTEXITCODE -ne 0) {
            throw "rc.exe failed with exit code $LASTEXITCODE"
        }
        $resArgs = @($resPath)
    } else {
        Write-Warning "rc.exe not found on PATH; building monoascii.exe without VS_VERSION_INFO resource."
    }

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
    ) + $resArgs + $libPaths + $libs + @(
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
