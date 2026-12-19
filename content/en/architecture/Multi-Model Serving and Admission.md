---
title: Multi-Model Serving and Admission
aliases:
  - Multi-Model Registry
  - Model Admission and Eviction
  - 多模型服务与内存准入
tags:
  - architecture
  - server
  - registry
  - multi-model
  - admission
  - eviction
status: maintained
lang: en
created: 2026-12-15
updated: 2026-12-15
translated_from: e02a74166150cb366ce48118514385a77c6ea84e
translated_at: 2026-12-18
---

# Multi-Model Serving and Admission

> [!summary] Question answered
> When one `nxrt-server` serves multiple models, how does it bring model declarations and discovery together, make atomic admission and LRU eviction decisions under model-count and byte limits without interrupting in-flight requests, isolate sessions with routing-layer leases, and reload configuration without downtime?

## 1. Model sources and configuration (`models_config.rs`)

`crates/nxrt-server/src/models_config.rs` uses `ModelSpec` to describe a
multi-model registry entry:

- `id`: the routing key used in the API request's `"model"` field.
- `path`: the model directory or weight path (`Arc<Path>`).
- `package_variant`: an optional, explicitly named model-package variant.
- `eager` (default `true`): load immediately at startup. Set it to `false` to register the model as available and defer loading until the first request or an explicit management call.
- `warmup` (default `false`): run one lightweight generation after each load to initialize runtime state that would otherwise be allocated lazily.
- `pinned` (default `false`): protect the model from LRU eviction under either the model-count limit or the byte budget.

`ModelReloadSource` wraps the two supported configuration sources so the server
can reuse them for hot reload:

- **`--models-config` (`ModelReloadSource::ConfigFile`):** a `models` list in TOML or JSON.
- **`--models-dir` (`ModelReloadSource::ModelsDir`):** `discover_model_directories` scans immediate subdirectories and registers only those validated by `ModelDirectory::load`. Examples include a flat ONNX-plus-tokenizer directory or a valid model-package directory; discovery does not rely on filenames alone. Each `ModelSpec` gets `id = <directory name>` and `eager = true`. Finding no valid model directories is an error, including on hot reload.

## 2. `ModelRegistry`, `ModelHandle`, and two levels of protection

`ModelRegistry` in `crates/nxrt-server/src/registry.rs` maintains two views:
models declared available (`available`) and models currently loaded and
resident (`models`). Each loaded model is wrapped in a shared `Arc<ModelHandle>`
that holds:

- Inference runtime state: `EngineDriver`, `Tokenizer`, `ChatTemplate`, `ResponseTemplate`, `ToolProtocol`, declared `GenerationDefaults`, `FimConfig`, multimodal/speech/image/World Model specifications, and `PreparedModel`.
- Atomic admission and lifecycle state: `last_request_at` (the LRU timestamp), `pinned`, `resident_bytes` (initialized from estimated disk size at construction), `active_requests`, and `warmed`.

In `ModelHandle::new`, the registry calls `engine.bind_model(&id)` to bind the
routing ID to the driver so that every session key and lease key uses the same
authoritative model identity.

Two independent kinds of protection serve different purposes:

1. **Model-level eviction protection (`registry.rs`):** `ModelHandle::is_eviction_protected` checks `pinned`, explicit RAII `ModelRequestLease` leases (which increment and decrement `active_requests` per request; the embeddings path holds one explicitly), in-flight handle references (`Arc::strong_count > 1`), and the underlying workers' active turn count. This prevents eviction from interrupting models serving requests.
2. **Exclusive session-level turn leases (`lease.rs`):** each model's worker pool allocates workers and engine session IDs independently. `SessionPlacement` already carries a model instance ID, but the global lease table must still partition leases by model key. `lease.rs` uses a lock table with eight shards (`DEFAULT_SHARDS = 8`) and the composite key `ModelSessionPlacement(ModelKey, SessionPlacement)` to acquire an exclusive lease **at the routing layer, before enqueueing**. If the same session already has a turn in flight, it immediately returns `PackageExecutionError::ExclusiveLeaseConflict` (HTTP `409 Conflict`) instead of silently queueing a second turn that could overwrite conversation state.

## 3. Strict byte-budget admission (`--max-loaded-memory`) and best-effort count eviction (`--max-loaded-models`)

The two capacity limits have different semantics:

- **`--max-loaded-memory` (strict two-phase admission):** before an on-demand load at run time, evict models as needed and reserve the bytes. Then recheck admission against the disk-size estimate before inserting the model. If the budget cannot accommodate it, the request returns HTTP `503 Service Unavailable` (`ModelMemoryBudgetExceeded`). At startup, eager loads run synchronously in sequence without concurrent reservations; an admission failure is a startup error.
- **`--max-loaded-models` (best-effort eviction after loading):** if only the count limit is configured, construct and insert the new model in `models` first, then use `enforce_eviction` to evict the least recently used idle, unprotected models. If every other loaded model is pinned or protected by in-flight work, `enforce_eviction` exits early. The load still succeeds without a `503`.

```mermaid
flowchart TD
    IN[Runtime Load under --max-loaded-memory<br/>estimate_model_path_bytes] --> PRUNE[prune_completed_retired_bytes<br/>sum loaded + in_flight_load + live_retired]
    PRUNE --> SIM{Phase 1: Simulate LRU victims<br/>skip loading_id / pinned / protected<br/>prefer non-default}
    SIM -->|Insufficient room| REJ[HTTP 503 ModelMemoryBudgetExceeded<br/>this simulation evicts 0 models + blocking summary]
    SIM -->|Fits budget| COMMIT[Phase 2: Remove victims + reserve in_flight_load_bytes<br/>release_handles outside lock]
    COMMIT --> LOAD[Construct ModelHandle]
    LOAD --> PUB[Pre-insert estimate re-check + publish<br/>post-insert best-effort enforce_eviction]
```

Byte-budget admission details:

- **Disk-size estimate (`estimate_model_path_bytes`):** `ModelHandle::resident_bytes()` always uses the disk-size estimate from `ModelHandle` construction, not measured RAM or VRAM. A single regular file contributes its file size. Sharded GGUF (`*-00001-of-0000N.gguf`) contributes the sum of all matching shards in the same directory. For a directory, the estimate counts regular-file bytes up to a maximum depth of 2 without following symlinks. This allows eviction before load-time allocation, rather than after an out-of-memory failure.
- **Three components of the budget (`total_accounted_bytes_excluding_load`):**
  1. Estimated bytes for loaded, resident models.
  2. Bytes reserved by other concurrent loads (`in_flight_load_bytes`), so concurrent loads of different model IDs cannot collectively exceed `--max-loaded-memory`.
  3. Bytes for removed models whose workers are still draining (`live_retired_bytes`). `remove_loaded` continues to account for them until exit witnesses for every worker on the handle have completed and `prune_completed_retired_bytes` clears the entry. A zero `Arc` count alone is not enough.
- **Two-phase simulation and its limits (`evict_for_incoming_budget`):** the first phase is a read-only simulation. It selects idle, unprotected candidates in ascending `last_request_at` order, preferring non-default models and falling back to the default model only if it is idle, unprotected, and the sole candidate. If the simulation cannot free enough space, it returns `ModelMemoryBudgetExceeded` with a `blocking` summary grouped by status (`pinned`, `in-flight`, `loading`, `draining-workers`), without evicting any models in that attempt. If the preflight already evicted models and construction or publication fails later, those evictions are not rolled back.
- **Graceful release (`release_handle`):** outside the lock, `Arc::into_inner` determines whether a removed handle has other holders. If not, it calls `shutdown()` synchronously and waits for workers to exit. If in-flight requests still hold `Arc<ModelHandle>`, the workers shut down when the last request finishes, without interrupting live responses.

## 4. Hot reloading configuration (`reload_from_source` / `reload_specs`)

`POST /v1/admin/reload` triggers a hot reload (HTTP `400` if no reload source
is configured). The server first **reads and validates the configuration source
outside the locks**, then takes `reload_lock` and the `policy_lock` write lock
to apply the registry diff. It releases `policy_lock` before eagerly loading
new or updated models one at a time:

1. **Preflight validation and status codes:** configuration errors such as duplicate IDs in a TOML/JSON file fail with an ordinary error in `ModelsConfig::validate`, which the endpoint maps to HTTP `500`. In `reload_specs`, ID conflicts with managed cache or preset registrations, or duplicate IDs in a directly supplied list of specs, return `ReloadConflictError`. This maps to HTTP `409 Conflict` and leaves the existing registry unchanged.
2. **Three types of changes** (HTTP `200` with a `ReloadReport` containing `added`/`updated`/`removed`/`unchanged`/`loaded`/`failed`):
   - **Removed (`removed`):** remove entries from `available` and `pinned_overrides`. Move loaded handles into `to_drain` for graceful release outside the lock; in-flight requests holding an old handle finish normally.
   - **Unchanged `path` and `package_variant` (`unchanged`):** loaded handles stay warm and continue serving. Only the effective `pinned` state is refreshed; if the configuration's `pinned` value changes, clear the runtime `pinned_overrides` entry. Reload loads an unchanged model only if it is not currently loaded and explicitly transitions from `eager: false → true`. It does not reload an unchanged `eager` model that was previously evicted. With `--model-cache-dir` enabled, startup normalizes configuration paths to absolute paths. Reload compares the newly read path directly to the stored path, so a relative path can be classified as `updated` and trigger replacement.
   - **Added or with a changed path or `package_variant` (`added` / `updated`):** commit the new registration and remove the old handle first, then attempt the eager load outside `policy_lock`. A failed load, including failure to fit the byte budget, is recorded in `ReloadReport.failed` and **does not restore the old handle**. The endpoint still returns HTTP `200`. Multi-turn sessions bound to the old worker pool do not automatically migrate to the replacement pool.

## 5. HTTP control plane and opt-in policies (`lib.rs`, `routes/admin.rs`)

- **`GET /v1/models`** (registered by default): lists the visible catalog without listing cache IDs that duplicate presets. It exposes lifecycle status (including downloads in progress and incomplete transfers), `executable`, cache ownership, and the `source` wire-format label. Non-cached base models all use `"models_dir"` regardless of whether they came from `--models-dir`. Input modalities (`architecture.input_modalities`) and `context_length` appear only if the model is loaded and supplies the corresponding metadata. With `--speculative-aliases` enabled, loaded models also get `model@<alias>` entries (see [[performance/Speculative Decoding and MTP]]).
- **Compatibility model-management endpoints** (the router checks `enable_admin_endpoints || enable_model_management_endpoints`; passing `--model-cache-dir` on the CLI automatically sets `enable_model_management_endpoints`): `POST /models/load`, `POST /models/unload`, and `POST /v1/speculative`. The related `/models` download and delete endpoints are registered separately; their handlers require a configured model manager (managed cache).
- **Admin endpoints** (require explicit `enable_admin_endpoints`):
  - `GET /v1/admin/models`
  - `POST /v1/admin/models/{id}/load`
  - `POST /v1/admin/models/{id}/warm`
  - `POST /v1/admin/models/{id}/pin` and `DELETE /v1/admin/models/{id}/pin`
  - `DELETE /v1/admin/models/{id}`
  - `POST /v1/admin/reload`
  - `POST /v1/admin/resources/vram-limit`

## Formal sources

- [`models_config.rs`](../../crates/nxrt-server/src/models_config.rs)
- [`registry.rs`](../../crates/nxrt-server/src/registry.rs)
- [`lease.rs`](../../crates/nxrt-server/src/lease.rs)
- [`lib.rs`](../../crates/nxrt-server/src/lib.rs)
- [`routes/admin.rs`](../../crates/nxrt-server/src/routes/admin.rs)
- [`routes/mod.rs`](../../crates/nxrt-server/src/routes/mod.rs)

## Related notes

- [[architecture/Inference Request Lifecycle]]
- [[architecture/Turn Transaction Lifecycle]]
- [[memory/Memory Management for Beginners]]
- [[performance/Speculative Decoding and MTP]]
