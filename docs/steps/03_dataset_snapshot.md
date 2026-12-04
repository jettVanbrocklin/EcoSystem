# Step 3 Acquire and preserve the dataset snapshot

[All step guides](./README.md)

## 1 Goal

Obtain the exact training and test files used by the experiment, preserve their original bytes, and make future loading independent of network access. The question this step answers is: which specific dataset version produced the results?

## 2 How the goal was reached

An explicit downloader acquired the CSV files and dataset card from the pinned revision `d7b9f23bce2f5cf02c3be85c38506cf386d9d0b2` of the synthetic plant-health dataset. It used Python's standard library rather than adding a separate dataset-library dependency.

The acquisition metadata recorded source URLs, revision, download time, row counts, file sizes, and SHA-256 checksums. A checksum is a fingerprint of file bytes: if the file changes, verification detects a different fingerprint. The source card was saved with the raw data so its synthetic-data cautions remained available offline. No license was declared at this revision, so the project did not invent one.

The files matched the expected structure: 2,000 training records, 500 test records, and 14 columns. The local loader checked the manifest, file hashes, required schema, numeric/text representations, and row counts. It did not download missing files automatically.

Repeating acquisition verified and reused a complete snapshot without rewriting it. A partial or unrecognized snapshot caused an error instead of being overwritten. Synthetic-fixture tests checked offline loading, corruption detection, missing setup, and schema/count failures. This stage verified structure, not test-label balance or predictive performance.

## 3 Why this step is needed in the pipeline

A dataset identifier alone is insufficient for reproduction because upstream files can change. Pinning a revision and preserving hashes ties every later split, model, and metric to specific input bytes.

Separating acquisition from loading also makes training predictably offline. A modeling command cannot silently replace its inputs with newly downloaded data. Preserving the source card keeps the data's intended use and limitations connected to the numerical results.

The raw snapshot becomes the fixed foundation from which Step 4 derives memberships and later steps derive features and models. It is preserved rather than cleaned or overwritten in place.

## 4 Repository resources

| Resource | What to look for |
| --- | --- |
| [Downloader](../../src/download_data.py) | Explicit acquisition, revision pinning, and overwrite protection. |
| [Local loader](../../src/data.py) | Manifest/hash, schema, dtype, and count verification without downloads. |
| [Shareable snapshot metadata](../../reports/dataset_snapshot.json) | Dataset identity, revision, source URLs, checksums, and source cautions. |
| [Raw-data directory](../../data/raw/) | Local original CSVs, source card, and manifest; these generated resources are ignored by Git. |
| [Snapshot tests](../../tests/test_data.py) | Offline, corruption, partial-snapshot, and validation checks on fixtures. |
| [Local setup](../../LOCAL_SETUP.md) | One-time acquisition command and subsequent offline loading instructions. |

## 5 Glossary

- **Dataset snapshot:** A preserved copy of the data as it existed at a particular version, rather than a live connection to changing upstream files.
- **Immutable:** Intended to remain unchanged after acquisition. Here the original raw files are preserved, and derived outputs go elsewhere.
- **Pinned revision:** The exact source version chosen for acquisition. Its identifier distinguishes that version from future changes to the dataset.
- **CSV:** Comma-separated values, a text format representing rows and named columns.
- **Dataset card:** Documentation accompanying a dataset, describing its construction, intended use, and limitations.
- **Standard library:** Modules included with Python itself, as opposed to separately installed packages.
- **Metadata:** Information describing the files and acquisition, such as URLs, revision, time, sizes, and checksums.
- **SHA-256:** A hashing algorithm that computes a 256-bit fingerprint from bytes. Matching hashes provide a strong check that the recorded file bytes have not changed; they do not establish that the data is scientifically valid.
- **Checksum or hash:** A computed file fingerprint used to detect changed or corrupted bytes.
- **Manifest:** A structured inventory describing the expected dataset files and the properties used to verify them.
- **Schema:** The expected table structure, including required column names and what kinds of values they contain.
- **Dtype:** Data type, such as numeric values or text. Parsing means converting stored text into the representation the program uses.
- **Training and test splits:** Separate data portions: training supports fitting/development, while the reserved test portion supplies the final evaluation after choices are fixed.
- **Synthetic fixture:** A small artificial dataset created specifically to test software behavior, rather than using the real project test split.
- **Provenance:** The recorded origin and processing history that connects a result to its specific inputs and methods.
- **Corruption:** An unintended change to stored data that makes its bytes differ from the preserved source.
