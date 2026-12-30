# Changelog

## 1.0.2 - 2026-12-30

- Removed the mock replay server from the free edition (it is a paid feature)
- The Lite distribution-contents test now reads the package version.

## 1.0.1 - 2026-12-30

### Added

- **Tool display names.** `record`/`import` keep the raw tool name and add `display_name` to a step only when the name contains ANSI escapes, control characters or bidi controls. Older cassettes without `display_name` still load.

### Changed

- **Faster diff.** `diff` loaded each cassette twice (once for the comparison, once for warnings). A per-process load cache now reuses an unchanged file. A diff of 100k calls went from about 38 s and 710 MB to about 20 s and 545 MB, with byte-identical output.

### Fixed

- Robustness fixes from the 2026-12-30 review: strict input checks, warnings for skipped lines and missing results, ignore rules, and visible escapes for ANSI, control and bidi characters in rendered output.

## 1.0.0

Initial release.
