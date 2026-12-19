---
title: Testing and Verification
aliases:
  - Validation Guide
  - Testing Guide
tags:
  - development
  - testing
  - ci
  - verification
status: maintained
lang: en
created: 2026-08-18
updated: 2026-12-15
translated_from: 026a605a915188db482eb652faa0d5d19ca23276
translated_at: 2026-12-18
---

# Testing and Verification

> [!summary] Question answered
> What is the smallest trustworthy validation path for a change in this
> repository?

The repository combines portable Rust code, native ONNX Runtime integration,
CUDA code loaded at runtime, plugins, Python bindings and concurrency
protocols. No single `cargo test` invocation proves all of them.

Use a validation ladder: start with the narrowest command that can falsify your
change, then expand to the affected integration and platform boundaries.

## The validation ladder

```mermaid
flowchart TD
    Format[Format and static structure]
    Unit[Changed crate unit tests]
    Integration[Cross-crate integration tests]
    Contracts[Protocol and ABI conformance]
    Platforms[OS / architecture / feature matrix]
    Hardware[Real backend and hardware tests]

    Format --> Unit
    Unit --> Integration
    Integration --> Contracts
    Contracts --> Platforms
    Platforms --> Hardware
```

| Layer | Typical evidence |
|---|---|
| Syntax and style | `cargo fmt` (see the Windows caveat below), Python syntax, generated-file checks |
| Type surface | targeted `cargo check --locked -p ...` |
| Behavior | targeted `cargo test --locked -p ...` |
| Lints | targeted `cargo clippy --locked -p ... --all-targets -- -D warnings` |
| Unsafe boundaries | Miri, ABI tests, ownership/lifetime conformance |
| Protocols | TLC plus independent trace replay |
| Platforms | Linux, Windows, macOS and architecture-specific CI lanes |
| Backends | real ORT/plugin/CUDA execution and hardware-required tests |

Do not jump directly to the slowest layer. A focused unit test gives a faster
and clearer failure than a workspace build. Do not stop at a fast layer when
the changed contract crosses a boundary.

## Start from the changed contract

Choose validation by behavior, not only by edited filename.

Examples:

- Changing a public trait requires its crate tests, implementors, consumers,
  rustdoc and compatibility adapters.
- Changing CUDA allocation requires memory accounting, EP dispatch and
  hardware-gated release tests—not merely CUDA feature compilation.
- Changing metadata parsing requires parser tests and the runtime path that
  consumes the parsed decision.
- Changing a plugin ABI requires host, plugin, short-struct/version and unload
  tests.
- Changing a concurrency transition requires its TLA+ model, negative control,
  trace schema and replay checker.

[[contracts/Runtime Contracts]] describes the contract families. This note
focuses on how to gather evidence.

## Rust workspace commands

Use the lockfile in validation:

```bash
cargo check --locked -p <changed-crate>
cargo test --locked -p <changed-crate>
cargo clippy --locked -p <changed-crate> --all-targets -- -D warnings
```

Add all tightly coupled crates to one invocation when the runner supports it:

```bash
cargo test --locked \
  -p nxrt-memory \
  -p nxrt-memory-governor
```

> [!warning] The workspace is not one portable test set
> Do not casually replace CI's explicit package selection with bare
> `cargo test --workspace`. Some members need additional native host tools or
> dependencies. For example, `nxrt-ort-sys` relies on `libclang` to generate
> bindings from headers in the repository, and some native crates also build
> C/C++ dependencies. The authoritative offline package set is produced by
> `.github/scripts/workspace_test_packages.py`.

Bare `cargo build` and `cargo test` use the workspace `default-members`. That is
still broader than most code changes need. Prefer targeted packages first.

`nxrt-ep-cpu` no longer depends on vendored MLAS and enables all operator
groups (`full`) by default. To verify a minimal operator set, use
`--no-default-features` and enable groups like `ops-core`, `ops-transformer`,
or `ops-cnn` as needed.

## Formatting (and the Windows caveat)

CI runs `cargo fmt --all -- --check` on Linux, where it works. **That command
cannot work on Windows in this workspace.** `cargo fmt --all` groups its
`rustfmt` invocations by Rust edition. With nearly 70 workspace members, the
largest edition group still passes hundreds of target root files to one
`rustfmt` invocation. The argument list exceeds Windows' roughly 32 KB
command-line limit and the command fails:

```
The filename or extension is too long. (os error 206)
```

Linux CI escapes this only because its `ARG_MAX` is far larger, around 2 MB.

On Windows, check formatting **per package** instead. `cargo fmt -p <pkg>`
invokes `rustfmt` once per package using the edition that package declares —
which matters, because this workspace is mixed-edition: most members are
edition 2024 and a few are 2021. Do **not** substitute a bare
`rustfmt --edition <E>` loop: with the wrong edition `rustfmt` misparses
2024-only syntax such as `let` chains and fails (`error: let chains are only
allowed in Rust 2024 or later`). Only cargo knows each package's declared
edition, so driving the check per package is the only correct approach.

```bash
# Check only the packages you changed (Windows-safe):
cargo fmt -p nxrt-memory -- --check
# Apply fixes to the same set:
cargo fmt -p nxrt-memory
```

The local pre-commit gate automates exactly this. Install it once:

```bash
bash scripts/install-hooks.sh
```

`install-hooks.sh` resolves the hooks directory through
`git rev-parse --git-common-dir`, so it works from the main checkout or from any
linked worktree (hooks are shared across all worktrees of a repository). The
installed `pre-commit` maps staged `.rs` files to their owning packages and runs
`cargo fmt -p <pkg> -- --check` on **only** those packages, which is both
Windows-safe and free of blocking on pre-existing formatting drift elsewhere in
the tree. It mirrors CI's scope precisely: files belonging to crates that are
not workspace members (such as the root `bench-*` crates, which CI's
`cargo fmt --all` likewise does not cover) are skipped with a warning rather
than blocked, and if `cargo metadata` cannot run at all the hook warns and lets
the commit through rather than locking you out of the repository.

## Feature-gated code

A green default-feature test does not compile every feature combination.
Validate the actual feature edge:

```bash
cargo check --locked \
  -p nxrt-ep-cuda \
  -p nxrt-python \
  --features nxrt-python/cuda
```

The repository's CUDA crates use dynamic loading. Linux and Windows CI can
compile CUDA integration without a CUDA toolkit or GPU. That proves feature
wiring and type correctness; it does not execute device behavior.

Real CUDA integration tests remain gated behind hardware-aware features or
runners. Report compile-only and runtime evidence separately.

## Test-honesty checks

An ignored test is not evidence that the test ran.
`.github/scripts/verify_cuda_test_honesty.py` audits the GPU test inventory
and skip conditions. It runs in two lanes:

- **CUDA compile lane** — the authoritative check. It builds the CUDA test
  targets twice, once without the `gpu-tests` feature and once with it. The
  set of targets and the set of test names within each target must be
  **identical** in both builds. This is the only check that can prove the
  inventories match, but it takes two full builds.
- **Rust quality lane** — checks the same rule by reading the source directly.
  It takes about a second and needs no CUDA toolchain (`--source-scan`, preceded
  by `--self-test`). It **supplements** the authoritative check, rather than
  replacing it: it cannot see tests generated by macro expansion or verify
  that the inventories match across the two feature configurations.

Both lanes are needed because the authoritative check runs only in a lane
that takes about 20 minutes and is often already red for other reasons. Authors
do not get the signal when they can act on it. This kind of defect therefore
kept recurring: issue #1875 took four PRs to clean up (#1881, #1911, #1920,
and #1927). **A check whose output no one can read in time is not a check.**

`is_cuda_test_target()` defines which CUDA test targets are covered: the
filename ends in `_gpu` **or** appears in `CUDA_TARGETS_WITHOUT_SUFFIX`
(currently `matmul_nbits_marlin_numerics`, which is covered even without the
`_gpu` suffix), **and** it is not in `ALWAYS_RUN`. Two rules apply:

1. **Every `#[test]` must be ignored**, or it will actually run on machines
   without a device:

   ```rust
   #[cfg_attr(not(feature = "gpu-tests"), ignore = "requires CUDA device")]
   #[test]
   fn kernel_matches_cpu() { /* ... */ }
   ```

   The only exception is `ALWAYS_RUN` (currently `suite_canary_gpu`). Its
   tests are **deliberately not ignored**, because their purpose is to run
   even when no device is available. Ignoring them would remove them from
   precisely the runs they are meant to monitor.

2. **Do not use `cfg` to remove tests from the inventory.**
   `#![cfg(feature = "gpu-tests")]` on the whole target,
   `#[cfg(feature = "gpu-tests")]` on a test or its enclosing `mod`, and
   `required-features` in the manifest all make the tests **disappear
   entirely** from the base configuration. This is more dangerous than
   breaking rule 1: the lane is green precisely because the tests are not
   there. Gate the **helper functions** instead, with a two-branch shim.
   The branches have the same name and signature, so the tests and their
   call sites stay unchanged in both configurations (from
   `crates/nxrt-cuda-memory/tests/vmm_release_quarantine_gpu.rs`):

   ```rust
   #[cfg(feature = "gpu-tests")]
   fn install_faults(allocator: &mut CudaVmmAllocator, plan: Arc<DriverFaultPlan>) {
       allocator.install_driver_faults(plan);
   }

   #[cfg(not(feature = "gpu-tests"))]
   fn install_faults(_allocator: &mut CudaVmmAllocator, _plan: Arc<DriverFaultPlan>) {
       unreachable!("driver fault injection is only compiled under the gpu-tests feature");
   }
   ```

   The feature-disabled branch is not executed in a normal run because every
   test that calls it is ignored. It uses `unreachable!()` to fail immediately
   if it does run (for example, with `--ignored`), instead of silently
   producing a bogus result. Its purpose is to keep the tests in both
   inventories.

   > A recurring pitfall: `#[cfg(any(test, feature = "gpu-tests"))]` **does not**
   > cover integration tests. `tests/*.rs` are separate crates that link against
   > the library built **without** `cfg(test)`, so the `test` branch does not
   > apply. The item is absent when `gpu-tests` is disabled, so importing it
   > with a top-level `use` gives `E0432`. This is why people reach for a
   > whole-target `#![cfg(...)]` to "fix" it. That is how #1854 removed thirteen
   > tests at once; they returned to the inventory only when #1927 switched
   > to a two-branch shim.

When adding a hardware-dependent test:

1. make the hardware requirement explicit;
2. keep compile coverage in a portable lane where possible;
3. ensure a real hardware lane selects it;
4. do not label an ignored or early-returning test as passing runtime evidence.

Static source audits can legitimately run without hardware when the property is
syntactic. For example, the CUDA capture-sync contract checks kernel sources
for capture-unsafe synchronization and is executed separately from GPU tests.

## Unsafe Rust and foreign interfaces

Normal tests cannot explore every invalid alias or pointer lifetime. The Miri
workflow runs selected tractable crates and pure-Rust ABI surfaces under
nightly Miri.

Miri is valuable for:

- ownership and aliasing assumptions;
- raw-pointer lifetime;
- use-after-free in pure Rust paths;
- ABI wrapper behavior that does not require native `dlopen`.

Miri cannot execute every C/CUDA/native loader path. Keep native smoke tests and
platform integration tests for those boundaries.

For a new unsafe surface, state why it is covered by Miri, a native integration
test, a documented external invariant—or more than one.

## Formal protocol checks

Concurrency protocols under `specs/tla/` use bounded TLC model checking. Their
negative configurations must fail with the intended counterexample; this
guards against vacuous models.

TLC proves the abstract model, not the Rust implementation. Protocol-changing
PRs must also emit lossless versioned traces and pass the independent replay
checker described in [[contracts/Formal Verification with TLA+]].

## CI lanes are evidence with different meanings

The main CI workflow separates concerns:

- fast formatting, build, test and Clippy lanes;
- explicit offline package sets;
- coverage lanes;
- native ORT and plugin integration;
- Linux and Windows CUDA feature compilation;
- CUDA test-inventory honesty.

Additional workflows cover:

- Miri for selected unsafe crates;
- RustSec advisory auditing;
- benchmark regression reporting;
- weight-cache and diff guards;
- package/wheel build and publication paths.

A failure in one lane should be attributed to the exact failed contract.
“CUDA CI failed” is too broad if CUDA compilation passed and a later
test-inventory audit failed.

### Two tiers of CI lanes: those that can block a merge and those that cannot

The `main` ruleset requires just two check contexts: **`Fast (Linux x86_64)`**
and **`Rust quality`**. Every other lane is advisory: a merge can go ahead
even if one goes red. So "this package has tests and CI runs them" does not
mean a failure can block a merge.

This is not theoretical. #1982 merged a failing `shape_dispatch_gate` into
`main` with both required checks green; the only red check was the advisory
`CLI ORT` lane. At the time no required lane ran tests for the six crates
`nxrt`, `-capi`, `-cli`, `-engine`, `-ort`, and `-server`. By definition the
`Fast` package set was **the whole workspace minus** those six, which at the
time would have triggered an ORT download by the bindings crate (now
`nxrt-ort-sys`). The three existing `cargo test` steps in `Rust quality` all
used `-p nxrt-ep-cpu`. See #2015.

The implication of the previous section is that **a check that cannot block a
merge fails in the same way as a check no one can read in time**. The former
is harder to spot because its output exists; it just has no effect on the
merge decision.

There are therefore two gates:

- `workspace_test_packages.py verify` — every workspace member must either
  belong to a test lane or have a reason recorded in `DENYLIST`. It answers
  "does any lane run it?"
- `workspace_test_packages.py verify-required-tier` — every member's tests
  must actually run in a job listed in `REQUIRED_JOB_NAMES`. It answers
  "can the lane that runs it block a merge?" This gate parses `ci.yml`
  directly to derive the package set instead of relying on a hand-maintained
  list. It counts only `cargo test` and `cargo llvm-cov`, not `cargo build`
  or `cargo clippy --all-targets`: the latter can compile the same test
  targets without executing any assertions.

The gate checks whether the command **will really run**, not just whether it
appears in the file. It does not count steps guarded by an `if:` other than
unconditional forms such as `success()` or `always()`, because they may be
skipped. It also excludes steps or jobs with `continue-on-error: true`, where
a failure can still report a green check; `cargo test … || true`; and piped
commands under GitHub's **default Linux shell**, `bash -e` **without
`pipefail`**, where the pipeline exits with the last command's status and a
test failure can be swallowed. Explicit `shell: bash` uses `-eo pipefail`, so
failures propagate and the command can count. Expressions the gate cannot
classify **never count** and are named on stderr, so uncertainty only makes
the gate stricter.

Five past misses share the same cause: quoted job keys or keys with trailing
comments, `if:`, step- or job-level `continue-on-error`, `|| true`, and pipes
without `pipefail`. The gate reads the workflow's **text**, not what GitHub
actually **executes**. There is **no proof this list is exhaustive**. It covers
the common property behind those five misses, and each miss has a self-test
case that fails if the corresponding handling is removed.

### Bad indentation removes a check instead of turning it red

Indent a job key by two extra spaces and the file is still **valid YAML**:
the job becomes a property of the preceding job. GitHub **stops emitting the
check for that job** instead of reporting an error. `gh pr checks` cannot say
that a check does not exist, so a merge criterion like `pending=0 && failed=[]`
also holds for a PR that removes a check (see #2052).

Only when the **whole file cannot be parsed** does this become "no checks are
reported," causing branch protection to block the merge. That does not happen
when the file stays valid and loses only one job. `parse_jobs()` therefore lists
the properties GitHub allows directly under a job. Any key at the job-key
indentation level that is not on that list is a **fatal error** that names both
the containing job and the key. A new job property will make the parser fail
**loudly**, where people can notice it.

One specific case this rule protects is the ORT test step in `CLI ORT`, guarded
by `if: runner.os == 'Windows'`. It is the **only step that runs tests for
those six crates on Windows**, a fact previously recorded only in `ci.yml`
comments. `verify-required-tier` therefore also asserts that a job on a
Windows runner still runs those six crates. The order matters: the parser
guard must run first for the Windows assertion to mean anything. If the job
has been swallowed into the preceding job's body, its step text is still
there, but it belongs to the wrong job.

One risk remains: this gate itself runs in `Rust quality`. If **that** job
is lost to indentation, the same change removes both the gate and the check.
`ci.yml` still has a backstop because it contains required checks: branch
protection blocks a merge if they disappear. A workflow with no required
jobs has no such backstop inside the repository.

Both gates are of the "passes if it sees nothing" kind, so
`workspace_test_packages.py self-test` requires them to fail when expected
and **checks the package names they report, not just the exit code**. If
`python` is missing the command exits 127; every `SystemExit` in the script
exits 1. The status alone cannot tell an intentional rejection from a crash.

`REQUIRED_JOB_NAMES` mirrors repository settings in code. The self-test catches
a renamed job, but **removing** a required check from the ruleset is invisible
from inside the repository. This is the only direction of drift the gate
cannot see, as documented in the source comments.

## When local and hosted evidence differ

First classify the difference:

| Difference | Example |
|---|---|
| Platform | Windows path/loader behavior |
| Architecture | ARM64 assembly or target-feature selection |
| Native dependency | ORT, `libclang`, C/C++ bindings or plugin loaders |
| Feature set | default build versus `cuda`/`native-backend` |
| Hardware | compile succeeds but device execution fails |
| Environment | downloaded artifact, cache or runner capacity |

Do not “fix” a real platform failure by weakening or skipping the test. If a
lane is blocked by infrastructure, preserve the successful sub-step evidence
and rerun on an equivalent runner; do not report the whole lane as passing.

## Evidence to put in a PR

Prefer exact, reproducible statements:

```text
cargo test --locked -p nxrt-memory-governor
64 passed; 0 failed

cargo check --locked -p nxrt-ep-cuda --features cuda
compile-only; no GPU runtime exercised
```

Include:

1. commands and relevant features;
2. pass/fail/ignored counts;
3. platform and hardware;
4. whether native dependencies were real, mocked or absent;
5. known coverage boundaries;
6. a link to the hosted lane when it adds distinct evidence.

Avoid “all tests pass” when only a targeted subset ran.

## A practical change checklist

1. Run `git diff --check`.
2. Format changed Rust.
3. Check and test the changed crate.
4. Test direct consumers when a public contract changed.
5. Run Clippy with warnings denied on affected targets.
6. Exercise changed feature combinations.
7. Run contract-specific validators, replay, ABI or generated-output checks.
8. Let hosted OS/architecture/native/hardware lanes add evidence unavailable
   locally.
9. Record limitations honestly.

## Known blind spots in the gate

The gate is itself an instrument, so its failure modes need to be written down
rather than left in the author's head.

- **Job-level `if:`.** Every job in `ci.yml` has
  `if: needs.changes.outputs.docs_only != 'true'`, and **a skipped required check
  satisfies the ruleset**. Proving a step is unconditional proves only that it
  runs if the job runs, not that the job runs at all. The gate now pins required
  jobs' conditionals to the known form and rejects conditions it has not
  accounted for. It does not evaluate them, so it is not a second implementation
  of the classifier.
- **Continued `cargo test` lines.** With a backslash-continued command, the
  fragment carrying `-p` does not contain the cargo invocation, so the gate
  does not credit coverage. This is **deliberately not fixed**: joining lines
  makes attribution more permissive, and this gate assumes false credit is
  fatal while missed credit is merely noisy. If a crate is run by a required
  lane in only this one place, the gate will reject it rather than let it
  through. Write the invocation on one line.
- **The list of required checks.** `REQUIRED_JOB_NAMES` mirrors the repository
  ruleset, which the workflow cannot read. A rename is caught (see mutation
  group M5), but the repository cannot see a required check removed from the
  ruleset.
- **Step-key column.** The number of spaces after `- ` is not fixed. Use the
  **least indented** line below the dash to get the key column; do not hardcode
  `dash+2`. Hardcoding it can discard `if:` as shell text and credit coverage
  to a guarded step. External review caught this, not the self-test.

The last point deserves emphasis. The self-test version that reported 30/30
had an arm meant to distinguish a job-level `if:` from a step-level `if:`, but
the arm **could not distinguish them**. The fixture contained both, and the
implementation took the first match. The arm would still pass if the regex
incorrectly matched both. Only after changing the fixture to contain just a
step-level `if:` did it fail when the regex was relaxed. **An arm that cannot
fail is not a control; it just restates the conclusion.**

## Related notes

- [[contracts/Runtime Contracts]]
- [[contracts/Formal Verification with TLA+]]
- [[performance/Performance Engineering Playbook]]
- [[observability/Tracing and Profiling]]
- [[execution/Plugin Execution Providers]]

## Formal sources

- [Main CI workflow](../../.github/workflows/ci.yml)
- [Miri workflow](../../.github/workflows/miri.yml)
- [Rust security audit](../../.github/workflows/audit.yml)
- [Workspace manifest](../../Cargo.toml)
- [TLA+ model index](../../specs/tla/README.md)
