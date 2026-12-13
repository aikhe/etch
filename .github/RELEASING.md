# CLI releases

The workspace version in `Cargo.toml` determines the tag and archive names. Tag `v0.1.0` produces archives such as `etch-0.1.0-windows-x64.zip`. The workflow never publishes automatically.

## Prepare

1. For subsequent releases, update `workspace.package.version`, run `cargo check --workspace`, and review the workspace entries in `Cargo.lock`.
2. Add `.github/releases/vX.Y.Z.md` for the exact version. Write short, user-visible highlights as bullets with bold lead-ins. The workflow adds the version, commit count, and distinct author count since the previous stable tag. Include compatibility changes. Keep signing and notarization details in the [CLI documentation](../README.md#cli). The workflow appends GitHub-generated notes under a collapsed **Full changelog**.
3. Open a PR. Changes to release notes, packaging, or the release workflow trigger the test and packaging jobs. Download each archive from the workflow run, extract it, and check the included sample on its target platform. Compare a flat icon, thin line drawing, and shaded image against their SVGs before signing off.

The changelog compares the latest published stable tag with the tested commit. For the first release it links to the full history through that commit. Using the commit SHA keeps the link valid before the new tag exists.

## Draft and publish

1. Merge the reviewed release changes. Under **Actions → CLI release → Run workflow**, select `main`. Leave the draft box unchecked for an artifacts-only rehearsal. Check it to prepare an unpublished GitHub Release after all checks pass.
2. Open **Releases** and review the draft. Confirm its target SHA matches the tested workflow run. Check the three archives, the three SHA-256 files, and the version reported by each extracted executable.
3. Select **Publish release** only after review. Confirm the tag points at the tested commit and download an asset from the public page to verify its checksum.

The draft job refuses to reuse an existing release or tag. If a draft is incomplete, inspect it before discarding it and rerunning. For a published defect, ship a new patch version and leave the original tag intact.

## Local rehearsal

From the repository root with Rust and Python 3 installed, run the following commands. On Windows use `python` for the last command.

```sh
cargo fmt --all -- --check
cargo test --workspace --locked
cargo test --locked -p etch --no-default-features
cargo build --release --locked -p etch-cli
python3 .github/package.py
```

The native archive and checksum appear in `target/dist/`. The packager tests the extracted binary with a generated PNG, batch conversion, stdout, and invalid input. Only the draft job receives write permission through the built-in GitHub token.
