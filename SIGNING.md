# Code Signing Policy

## Status

Official Windows binaries (`monoascii.exe` and `monoascii-studio.exe`) published in GitHub Releases are **currently unsigned** pending onboarding with the SignPath Foundation.

Until signed releases are active, you can verify every downloaded archive before running it:

1. **SHA-256 checksums:** Compare your download against `SHA256SUMS.txt` attached to the same release:
   ```powershell
   Get-FileHash .\monoascii-windows-x86_64.zip -Algorithm SHA256
   ```
   ```bash
   sha256sum -c SHA256SUMS.txt --ignore-missing
   ```
2. **GitHub build provenance attestation** (enabled on releases after `v0.1.0`):
   ```bash
   gh attestation verify monoascii-windows-x86_64.zip --owner devadansaikia
   ```

## Build Origin

Official release binaries are built **exclusively** from tagged commits on GitHub via [`.github/workflows/release.yml`](.github/workflows/release.yml). Binaries are never built locally on a developer machine and manually uploaded to GitHub Releases.

## Team Roles

Signing and release control roles are documented below:

- **Author:** `@devadansaikia`
- **Reviewer:** `@devadansaikia`
- **Approver:** `@devadansaikia`

The maintainer account enforces two-factor authentication (2FA) on both GitHub and SignPath. As additional maintainers join the project, the Reviewer and Approver roles will be separated across distinct accounts.

## Privacy & Security

`MonoASCII` and `MonoASCII Studio` run **100% locally** on your machine:

- **Zero network requests** at runtime (no cloud processing, no update checker, no external font/asset downloads).
- **Zero telemetry**, analytics, or crash reporting.
- **Zero data collection** or accounts.

Video processing invokes a user-installed local `ffmpeg` / `ffprobe` binary when available.

## System Changes & Uninstallation

- **Windows (portable `.zip`):** Makes **no registry changes**, installs no background services, and writes no system-wide files. Uninstall by deleting the extracted folder (and optionally `%APPDATA%\monoascii` if you want to remove saved presets).
- **Linux (source install):** Removes cleanly via `make uninstall` (plus deleting `~/.config/monoascii` if desired).
- **macOS:** Remove the extracted binaries (and optionally `~/Library/Application Support/monoascii`).

## Security & Misuse Reporting

Please report security vulnerabilities, signing issues, or suspected misuse via:

- **GitHub Security Advisories:** <https://github.com/devadansaikia/monoascii/security/advisories>
- **GitHub Issues** (for non-sensitive bugs): <https://github.com/devadansaikia/monoascii/issues>

## SignPath Acknowledgement

*Upon onboarding with the SignPath Foundation, signed releases will carry the following acknowledgement:*

> Free code signing provided by [SignPath.io](https://signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).
