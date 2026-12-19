---
title: Tiered KV Prefix Cache
aliases:
  - Prefix Cache
  - RAM and SSD KV Cache
  - 两层分块 KV 前缀缓存
tags:
  - memory
  - kv-cache
  - prefix-cache
  - security
  - storage
status: maintained
lang: en
created: 2026-12-15
updated: 2026-12-15
translated_from: 4fe3a7c53f52177417e9ceee46d8b4e94546046d
translated_at: 2026-12-18
---

# Tiered KV Prefix Cache

> [!summary] Question answered
> How can long system prompts and multi-turn conversation prefixes reuse KV and hybrid-model
> recurrent state across requests and even across process restarts, while keeping the cache
> robust through asynchronous disk writes, frame integrity checks, bounded reads, and confined
> directory access?

## 1. Two complementary in-memory prefix caches

`nxrt-kv` provides two prefix-reuse primitives that serve different purposes and do not replace
one another:

| Primitive | Source location | Organization | Use cases |
|---|---|---|---|
| `PrefixCache` | `crates/nxrt-kv/src/prefix_cache.rs` | In-process radix trie. Nodes store `PageTable` physical `PageId`s and opaque snapshots separately, queried via `lookup`/`lookup_shared` and `lookup_snapshot`, respectively. The latter selects the deepest snapshot before attempting a downcast. | Share physical pages within a live process (CoW `ref_count > 1`), or attach and retrieve state snapshots at arbitrary token boundaries. |
| `TieredPrefixStore` | `crates/nxrt-kv/src/tiered_prefix_store.rs` | Content-addressed SHA-256 block chain (hot RAM tier + cold SSD tier, with a recurrent sidecar for the exact block boundary). | Large two-tier cache, cross-session reuse of serialized byte blocks, and restoration of hot prefixes after a service restart. |

The rest of this note covers the design, data layout, and persistence constraints of
`TieredPrefixStore`.

## 2. Why blocks use a fixed width and chained SHA-256

Hashing the entire token sequence can only match an identical prompt, while indexing each
token on disk would create a huge number of small files. `compute_prefix_block_chain` divides
the prompt into whole blocks of a fixed width. The default is
`DEFAULT_PREFIX_BLOCK_TOKENS = 256` tokens, configurable through `TieredPrefixConfig::block_tokens`.
`TieredPrefixStore::open` enforces a lower bound with `.max(1)`. A direct call to
`compute_prefix_block_chain` with `block_tokens == 0` returns an empty chain.

1. **Deliberately leave at least 1 trailing token**: There are `(tokens.len() - 1) / block_tokens`
   full blocks (an empty chain is returned when `tokens.len() <= block_tokens`). This gives the
   caller at least 1 suffix token to run through a forward pass and obtain final logits after a hit.
2. **Chained hashing binds the full context**: The `PrefixBlockHash` (32 bytes) for block `i`
   is the SHA-256 digest of these fields in order:
   ```text
   SHA-256(
       "nxrt-tiered-prefix-v1"
       || u64_le(namespace.len())
       || namespace
       || u64_le(block_tokens)
       || parent_hash          // 32 zero bytes for block 0; digest of block i-1 thereafter
       || token[i*B]..token[(i+1)*B]   // each u32 is encoded little-endian
   )
   ```
   `TieredPrefixStore` does not encode model or precision information itself. It relies on
   the caller to encode the model, quantization, KV dtype, and conditioning identity in
   `namespace`. Assuming SHA-256 collision resistance, different `namespace` or `block_tokens`
   values and prefixes that diverged earlier all produce different digests, with no separate
   on-disk prefix tree needed.
3. **Longest-prefix lookup (`find_longest_prefix`)**: The input `chain` is assumed to be
   ordered from shallowest to deepest. The lookup scans in reverse and stops (`break`)
   at `token_len <= min_tokens`. It calls `get` only once per candidate and returns the
   first (deepest) hit with `block.token_len == token_len`. If the returned block's
   `token_len` does not match, it does not try a colder tier for the same hash.

## 3. Two-tier reads and writes with asynchronous disk persistence

```mermaid
flowchart LR
    PUT[put hash, block] --> RAM[RAM hot tier<br/>bounded LRU map]
    PUT -- try_send non-blocking --> QUEUE[pending map + sync_channel<br/>cap=64 · max_pending_write_bytes]
    QUEUE --> BG[nxrt-kv-ssd-writer thread<br/>sidecar first, then .nxkv]
    BG --> SSD[SSD cold tier<br/>&lt;root&gt;/&lt;hex0..2&gt;/&lt;hash&gt;.nxkv<br/>_recurrent_sidecars/&lt;sig&gt;/&lt;hash&gt;.nxrec]

    GET[get hash] --> RAM
    GET -. miss .-> QUEUE
    GET -. miss .-> SSD
    SSD -- sync read, verify & promote --> RAM
```

- **Write path (`put`)**: After locking the internal state, it immediately updates the hot
  RAM LRU tier bounded by `ram_max_bytes`. A block is not retained in RAM if its
  `total_bytes` (KV and optional sidecar payload bytes, excluding frame headers) exceeds
  `ram_max_bytes` or the limit is `0`. If the tier exceeds its budget, it evicts entries
  with the smallest `last_access` and increments `ram_evictions`.
  - If SSD is enabled, the payload meets `bytes <= ssd_max_bytes`, the `hash` is absent
    from both `ssd` and `pending`, and adding the write would not exceed
    `max_pending_write_bytes` (default `1 GiB`), it records the write in `pending`
    and uses nonblocking `try_send` on a bounded `sync_channel`
    (`WRITER_QUEUE_CAPACITY = 64`) to send it to the background `nxrt-kv-ssd-writer` thread.
    Ineligible writes, for instance when SSD is disabled, the block is too large, or
    it already exists, are silently skipped. If the pending limit is exceeded or the
    channel is full or disconnected, it rolls back `pending` accounting and increments
    `ssd_writes_dropped`. **Enqueuing never waits for disk I/O or a free channel slot.**
- **Read path (`get`)**: Looks up the block under lock in `RAM → pending → SSD` order:
  - A hit in `RAM` or in `pending` before the write reaches disk returns `Ram` or
    `PendingWrite` directly. When `require_sidecar_sig = Some(sig)`, the block must have
    a `recurrent_sidecar` and its original `sidecar_sig == sig`. A pending hit also
    repopulates RAM synchronously if `ram_max_bytes` allows it.
  - On an `SSD` index hit, the calling thread reads and validates the whole frame
    **synchronously** through the confined directory handle. After successful validation,
    it tries to promote the block to RAM under the `ram_max_bytes` policy and returns
    `TieredPrefixHitTier::Ssd`.
- **Asynchronous page cache warming (`prefetch`)**: Uses `try_send` to request best-effort
  warming only for blocks already indexed in `ssd` and absent from `RAM`/`pending`. Send
  failures are ignored. The background thread reads each file sequentially using a 64 KiB
  buffer, up to `min(ssd_max_bytes, 4 GiB)` including the header, to warm the OS page cache.
  It does not validate frames or promote blocks into RAM.

## 4. Recurrent sidecars for hybrid models: Atomic per-file publication and read-time pairing

A pure Transformer needs only its KV tensors restored. A hybrid architecture with state
from Gated DeltaNet, CausalConv, or PLE must restore recurrent state at the exact same
block boundary.

`TieredPrefixBlock` carries that state through the optional sidecar and its signature:
`recurrent_sidecar: Option<Vec<u8>>` and `sidecar_sig: String`.

- **On-disk sharding**:
  - Main KV block: `<root>/<hex[0..2]>/<hash>.nxkv` (one layer of 256 hexadecimal shards
    under the root, to avoid too many entries in a single directory).
  - Paired sidecar: `<root>/_recurrent_sidecars/<sanitized_sig>/<hash>.nxrec`. `sanitize_sig`
    keeps only ASCII letters, digits, `_`, and `-`, limits the result to 48 characters,
    and substitutes `"default"` for an empty string. Sanitized path names do not
    necessarily map one-to-one to original signatures.
- **Two versioned frame formats and integrity checks (trusting cache writers)**:
  - Sidecar frame (`SIDECAR_MAGIC = b"NXRECS02"`, 56-byte header):
    `magic(8) || u64_le(token_len) || u64_le(payload_len) || frame_sha256(32) || payload`.
    `frame_sha256` is the SHA-256 digest of
    `magic || expected_block_hash || u64_le(token_len) || u64_le(payload_len) || payload`.
  - Main KV frame (`BLOCK_MAGIC = b"NXKVBLK3"`, 88-byte header):
    `magic(8) || u64_le(token_len) || u64_le(payload_len) || frame_sha256(32) || paired_sidecar_sha256(32) || payload`.
    `frame_sha256` is the SHA-256 digest of
    `magic || expected_block_hash || u64_le(token_len) || u64_le(payload_len) || paired_sidecar_sha256 || payload`.
    With no sidecar, `paired_sidecar_sha256` is 32 zero bytes.
  - These digests are **unkeyed SHA-256 checksums**, intended for trusted cache writers.
    They reliably detect disk bit flips, truncation, corrupt header fields, files swapped
    across hashes without recomputing the digest, and mismatched sidecar generations.
    They do not protect against a malicious writer with write access to the cache directory
    who recomputes the entire frame digest; directory permissions are the safeguard
    against that threat.
- **Atomic per-file publication (not a two-file atomic transaction)**: `writer_loop`
  uses `write_framed_atomic` to publish `.nxrec` first, skipping the main block write if
  that fails. It then writes the sidecar digest to the `.nxkv` header and publishes
  `.nxkv` separately. Each file is published via `temp -> sync_all -> rename`, with no
  parent-directory fsync. If `.nxrec` succeeds but `.nxkv` fails, the already published
  `.nxrec` is not rolled back; it remains for later cleanup as an orphan, possibly at
  restart. The worker clears `pending` accounting on success or failure. Only after
  successful publication does it update the `ssd` index, accounting for actual disk
  bytes including frame headers, and perform LRU eviction under `ssd_max_bytes`.
- **Read-time pairing and signature handling**:
  - When `require_sidecar_sig = None`, SSD reads use the indexed `entry.sidecar_rel`
    and the returned block's `sidecar_sig` is an empty string.
  - When `require_sidecar_sig = Some(sig)`, SSD reads locate the sidecar with the
    sanitized `sidecar_rel_path(sig, hash)` and return the caller's original `sig`
    on success.
    - If the requested path is missing or is not a regular file, `get` only increments
      `misses`. It removes the index entry and attempts to delete `.nxkv` only if that
      entry's own `entry.sidecar_rel` is also missing.
    - If there is a regular file at that path but validation fails (for example, because
      of an older generation or a mismatched sidecar), `read_ssd_block` returns an error
      and triggers the general corruption handler. It increments both
      `corrupt_rejections` and `misses`, removes the index entry, and attempts to delete
      the `.nxkv` and `sidecar_rel` recorded in the index.
  - `read_ssd_block` checks the pairing exactly: if `paired_sidecar_sha256` is all
    zeroes, there must be no sidecar. Otherwise a sidecar must exist, both
    `token_len` values must match, and the `.nxrec` digest must equal
    `paired_sidecar_sha256`.

## 5. Disk persistence security and robustness boundaries

1. **Confined directory handles and platform differences**:
   - **Cross-platform baseline**: All SSD reads, writes, scans, warming, and deletions
     use paths relative to a `cap_std::fs::Dir` handle. Temporary files are created
     exclusively with `create_new(true)` (`<name>.tmp.<pid>.<seq>`, with best-effort
     cleanup on failure). After opening an existing file, the implementation checks
     `meta.file_type().is_file()` on the handle.
   - **Additional Unix hardening**: `open_confined_cache_root` opens the root directory
     with `O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK` (without following symlinks in the
     final path component; it creates the directory with `0o700` if missing).
     On the open fd, it verifies `meta.uid() == geteuid()` and `mode & 0o022 == 0`.
     Regular reads add `O_NOFOLLOW | O_NONBLOCK`, and temporary files are written with
     `0o600` permissions, avoiding final-component symlink traversal or blocking on FIFOs.
   - **Non-Unix platforms**: Check the path with `symlink_metadata` or create the directory
     with `create_dir_all`, then call `Dir::open_ambient_dir`. This does not provide the
     same protection against a TOCTOU window, the `O_NOFOLLOW`/`O_NONBLOCK` behavior, or
     the `uid`/`0o022` permission checks.
2. **Bounded reads and a trailing-byte probe per frame**: `read_framed_bounded` limits an
   individual frame's declared payload to `min(ssd_max_bytes, MAX_SINGLE_FRAME_BYTES)`
   (`4 GiB`). It checks integer conversions and `header_len + payload_len == meta.len()`,
   reserves capacity with the fallible `Vec::try_reserve_exact`, and probes for 1 more
   byte after `read_exact` to reject any extra byte visible where EOF was expected.
   The bound applies to each read frame's payload allocation, with no additional 4 GiB
   limit on the write path. Total memory for concurrent reads or for holding both KV
   and sidecar payloads is still governed by the process's overall memory and the
   `ssd_max_bytes` budget.
3. **Restart scanning and best-effort cleanup of orphaned sidecars**:
   `TieredPrefixStore::open` uses `scan_existing_ssd_dir` to scan 2-digit hexadecimal
   shard directories that are not symlinks and regular files under `_recurrent_sidecars`,
   ignoring staging files with `.tmp.` in their names. The scan reconstructs candidate
   pairings by filename alone, without parsing frames. If the same hash has sidecars
   in multiple signature directories, only the last candidate scanned is kept.
   The scan uses `.nxkv` `mtime` to initialize eviction order (replaced by in-process
   access order at runtime). If over budget, it tries to delete `.nxkv` files and their
   associated `.nxrec` files in pairs, oldest first. At the end of startup scanning,
   it makes a best-effort attempt to delete any sidecar without a matching `.nxkv` when
   `scan_start_ms.saturating_sub(sidecar_mtime_ms) > ORPHAN_SIDECAR_GRACE_SECS * 1000`
   (`60` seconds; missing or pre-epoch `mtime` is treated as `0`, and future timestamps
   have age `0`). It does not recheck for `.nxkv` before deleting. This reduces the
   likelihood of a race with concurrent writers but does not guarantee safe concurrent
   reclamation.

## Formal sources

- [`tiered_prefix_store.rs`](../../crates/nxrt-kv/src/tiered_prefix_store.rs)
- [`prefix_cache.rs`](../../crates/nxrt-kv/src/prefix_cache.rs)

## Related notes

- [[memory/Virtual Memory for KV Cache]]
- [[memory/Memory Management for Beginners]]
- [[performance/Chunked Prefill]]
- [[architecture/Turn Transaction Lifecycle]]
