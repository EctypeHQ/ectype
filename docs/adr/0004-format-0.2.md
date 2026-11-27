# ADR-0004: Format 0.2.0 (boolean labels, fixed target paths, hardened loading)

**Status:** Accepted (2026-11-25)

## Context
A review of the `.dfp` format found problems that need format-level fixes:

- String-coded booleans ("Y"/"N", "Yes"/"No", "T"/"F") could not be decoded back to their source spellings. Nothing in the manifest recorded them.
- `targets.calibration_ref` could point at `targets/sealed.json`, which gave the calibrator every sealed target.
- `ArrayStore.ref()` mapped different logical names to one file (`"a b"` and `"a_b"`), so one column could silently use another column's arrays.
- The loader did not bound decompression, trusted `.npy` headers, and refused newer minor versions outright even though design section 4.4 says they must load with warnings.

## Decision
`FORMAT_VERSION` is now **0.2.0**. Every change is additive or a tightening that files written by 0.1.0 already satisfy, so 0.2.0 readers load 0.1.0 files unchanged.

### Schema (`manifest.schema.json`)
1. **`ColumnSchema.bool_labels`** (new, optional, default `null`): `[false_label, true_label]`, the source's own spellings of a string-coded boolean. When it is set, `io.values` decodes generated values to exactly these strings (as `Categorical` if the source was categorical). When it is `null`, decoding falls back to case-insensitive truthiness and yields `pl.Boolean` (integer-coded flags stay 0/1).
2. **`TargetsSection.calibration_ref`** is restricted to the constant `"targets/calibration.json"`, and **`TargetsSection.sealed_ref`** to `"targets/sealed.json"`. These were the defaults, and nothing ever wrote anything else.

### Container semantics (no schema change)
3. **Array file names** are `arrays/<sanitised name>-<12 hex of sha256(name)>.npy` (the sanitised part is capped at 96 characters), so names are injective. `ArrayStore.put` never overwrites an existing entry: an identical array reuses its ref, and a different array gets a fresh suffixed ref. Readers treat array paths as opaque, so 0.1.0 names still load.
4. **Only referenced arrays** are written, meaning any `arrays/*.npy` string in the manifest, including free-form sections such as `temporal`. On load, an archive holding an unreferenced array is an `IntegrityError`. `content_hash()` covers only referenced arrays.
5. **The target files' `kind`** must match their path (`calibration` and `sealed`). This is checked on load and in `open_seal()`.
6. **Bounded decompression.** Each member is streamed with a hard cap of 1 GiB per member and 2 GiB in total, and a 250:1 compression-ratio cap for members over 8 MiB. A member that inflates past its declared size is rejected. Every ZIP/DEFLATE error is raised as an `IntegrityError`.
7. **`.npy` header validation.** The header is read with `numpy.lib.format`, and `prod(shape) * itemsize` must equal the payload length before anything is allocated. Object dtypes are rejected.
8. **Minor-version tolerance** (design section 4.4). For a newer minor version of the same major, unknown keys are stripped recursively before validation, from the manifest and from the target sets, and are listed in a `UserWarning`. Any other validation error still fails. Unknown fields in the reader's own or an older minor version remain an error. A different major version, or a version string other than `MAJOR.MINOR.PATCH`, raises a `VersionError`.

### Documentation
9. `docs/format/README.md` now states that the checksums and the seal hash protect integrity, not authenticity: they are plain SHA-256 values that anyone can regenerate.

## Consequences
- Fingerprint bytes change: array file names now carry a hash, and unreferenced arrays are no longer saved. Content hashes of existing in-memory fingerprints change for the same reasons.
- The structural profiler must fill `bool_labels` for string-coded booleans to get exact source spellings back. Until it does, those columns decode as `pl.Boolean`.
- An engine that wrote 0.2.0 files with `bool_labels` set cannot have them read by a 0.1.0 engine, which forbids unknown fields. This is the usual minor-version direction.
