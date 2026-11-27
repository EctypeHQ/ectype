# Security policy

## Reporting a vulnerability

Please report security problems privately through GitHub's
[private vulnerability reporting](https://github.com/EctypeHQ/ectype/security/advisories/new).
Do not open a public issue.

Include what you can:

- the Ectype version and the fingerprint format version (`ectype --version`);
- a description of the problem and its impact;
- steps or a small script that reproduces it;
- a `.dfp` or `.dfpr` file that triggers it, if it involves loading.

We aim to acknowledge a report within three working days and to keep you informed as it is
investigated and fixed. Please give us reasonable time to release a fix before you disclose
publicly.

## What counts

The following are in scope:

- **Loading a fingerprint must never execute code,** read or write outside the archive, or use
  unbounded memory. Any `.dfp` or `.dfpr` file that does is a vulnerability.
- **Disclosure policy violations.** A fingerprint fitted under a policy must not store values
  the policy forbids: rare categories below the support minimum, exact extremes, or raw rows.
- **Sealed targets reaching the calibrator** or any non-validation code path.
- **The expression grammar** evaluating anything outside its documented, closed set.
- **The read-only SQL guard** allowing a statement that changes state.

## What does not count

- Synthetic data is not automatically anonymous. Disclosure policies reduce risk; they are not
  differential privacy, and the privacy attack suite reports empirical results, not guarantees.
  A successful attack that stays within those documented limits is a research finding, and we
  would still like to hear about it in a normal issue.
- Problems that require an attacker who can already run code on the machine.

## Supported versions

Ectype is in alpha. Security fixes are made on the latest release only.
