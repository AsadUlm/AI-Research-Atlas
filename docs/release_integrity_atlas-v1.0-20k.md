# Verification of the original dataset release

Checked the local ZIP, then downloaded the specific asset and checksum companion from the authenticated GitHub release for tag `data-v1.0-20k`. The ZIP CRC check and scratch installation passed separately for each archive.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| Local companion expected ZIP digest | | `25b5e0c6e48c977535d6e52ffbd4bdf6ff87674048316d40e0002438560cc583` |
| Local `dist/atlas-v1.0-20k.zip` | 30,951,202 | `25b5e0c6e48c977535d6e52ffbd4bdf6ff87674048316d40e0002438560cc583` |
| Downloaded GitHub asset | 30,951,202 | `25b5e0c6e48c977535d6e52ffbd4bdf6ff87674048316d40e0002438560cc583` |
| Downloaded GitHub companion expected ZIP digest | | `25b5e0c6e48c977535d6e52ffbd4bdf6ff87674048316d40e0002438560cc583` |
| Team Member 2's reported `atlas-v1.zip` | Unknown | `563737264f52777cfe6f6a33d0af617eb9493453a137c60dd7eb3b8d1c8cbbe5` |

All 26 hashed payloads in the downloaded ZIP matched the local archive's internal manifest. All 26 installed repository files also matched that manifest. The teammate [reported](../team/02_association_rules/results/verification_20k.json) 26 matching payloads and a successful dataset-manifest check for their copy. A filename change alone leaves SHA-256 unchanged. Different ZIP compression or container metadata could explain the teammate's result. Establishing the exact cause requires that copy to compare ZIP member order, timestamps, attributes and compressed streams.

The current published assets form a matching pair. Use the tag's original asset and sidecar together. For a transferred copy, verify the ZIP before installation and record the source of any different container. [Original GitHub release](https://github.com/AsadUlm/AI-Research-Atlas/releases/tag/data-v1.0-20k)

