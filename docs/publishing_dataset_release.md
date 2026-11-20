# Publishing the Dataset Archive

For the maintainer (Member 1). The original GitHub Release has been verified. See the [integrity report](release_integrity_atlas-v1.0-20k.md) for downloaded asset hashes and the [NLP guide](nlp_citation/README.md) for release preparation for the separate census.

| Item | Value |
|---|---|
| Archive | `dist/atlas-v1.0-20k.zip` (30,951,202 bytes, 26 data files) |
| Checksum file | `dist/atlas-v1.0-20k.zip.sha256` |
| SHA-256 | `25b5e0c6e48c977535d6e52ffbd4bdf6ff87674048316d40e0002438560cc583` |
| Release tag | `data-v1.0-20k` |

`dist/` is ignored by Git, so the archive never enters the repository history. The build is deterministic: rebuilding from the same data gives the same hash. If the hash above differs after a rebuild, the data changed, so stop and find out why.

## Before publishing

1. The first commit is pushed, and the code on GitHub is the version you reviewed.
2. Rebuild and check:

   ```bash
   python -m src.shared.dataset_comparison --verify
   python -m src.shared.dataset_archive build
   cd dist && sha256sum -c atlas-v1.0-20k.zip.sha256
   ```

3. Confirm the repository is the one you intend, and decide whether it is public. Release assets of a public repository are public.
4. Confirm you are happy to share the data: OpenAlex states it is CC0, but check the current terms.

## Publish with the website

1. Open the repository on GitHub, then **Releases**, then **Draft a new release**.
2. **Choose a tag**, type `data-v1.0-20k`, and create it on publish, targeting `main`.
3. Title: `Dataset atlas-v1.0-20k`.
4. Drag in **both** `atlas-v1.0-20k.zip` and `atlas-v1.0-20k.zip.sha256`.
5. Paste the description below.
6. Tick **Set as a pre-release** if you want a trial run first, otherwise publish.

## Publish with the GitHub CLI

```bash
gh auth login
gh release create data-v1.0-20k \
  dist/atlas-v1.0-20k.zip dist/atlas-v1.0-20k.zip.sha256 \
  --title "Dataset atlas-v1.0-20k" \
  --notes-file docs/release_notes_atlas-v1.0-20k.md \
  --target main
```

Add `--draft` to create it unpublished and inspect it on GitHub first. That is the safer way.

## Release description

Use `docs/release_notes_atlas-v1.0-20k.md`.

## After publishing

1. In a scratch folder, download the asset from the Release page, not from your disk.
2. Run `sha256sum -c atlas-v1.0-20k.zip.sha256`.
3. In a fresh clone, run `python -m src.shared.dataset_archive install <zip>` and then `python -m src.shared.dataset_comparison --verify`.
4. Tell the team the tag name. Do not send the file another way, so everyone uses the same bytes.

## Versioning

Never replace an asset under an existing tag. A change to the data, even a small fix, is a new dataset version: new tag, new archive name, and a new definition fingerprint if the AI definition changed.
