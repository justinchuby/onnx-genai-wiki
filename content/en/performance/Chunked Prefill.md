---
title: Chunked Prefill
aliases:
  - 分块 Prefill
  - Chunked Prefill and Query Padding
  - Prefill 查询轴补齐
tags:
  - performance
  - prefill
  - attention
  - kv-cache
  - kernel-cache
status: maintained
lang: en
created: 2026-08-19
updated: 2026-12-18
translated_from: ed5a27fca1848bcdbc5d6c27af9a1cf5b5d9f4a9
translated_at: 2026-12-18
---

# Chunked Prefill

Prefill processes the prompt and establishes the model's initial state.
Processing a long prompt in chunks can lower the peak temporary memory of a
single forward pass. The cost is running the graph more times; the right
chunk width depends on the model and device.

## How each chunk picks up where the last one left off

For example, a 1,137-token prompt can be split into `512 + 512 + 113`. The
first chunk computes its keys and values and stores them in the KV cache. The
second chunk reuses those cached keys and values and computes new ones only
for its own 512 positions. In causal attention, the mask determines what
earlier positions each position can see, regardless of chunking. Sliding-window
models still limit access to earlier positions according to their window.

Chunking therefore preserves the same visible history; it does not make each
chunk attend only to itself. Specific kernels may use a different order of
floating-point operations for different shapes. Compare runs on the same model
and device to check for numerical differences or differences in generated output.

Some attention implementations separate the cache's **physical capacity** from
its **actual valid length**. Finishing a chunk advances only the valid length;
the cache can retain its original allocation and shape. This helps the runtime
reuse kernels, but not every KV layout works this way. A cache bound by its
logical length still grows as the history grows. See
[[memory/Virtual Memory for KV Cache]].

## Do smaller chunks always save memory?

Smaller chunks mean fewer query rows to process at once in a forward pass.
For kernels that materialize attention scores, this usually reduces temporary
buffer space. The cache still grows with the number of valid positions already
processed. Chunks that are too small also increase the number of launches and
make it harder for large matrix operations to fully utilize the device. Models
that support chunking can declare the chunk width in their inference metadata:

```yaml
runtime_configurable:
  chunked_prefill:
    chunk_size: 512
```

## Why some CUDA paths pad the final chunk

The final chunk can have any width from one request to the next. If every
width needs a shape-specific kernel, a process that keeps serving new
requests has a hard time reusing kernels it has already compiled.

On eligible native CUDA attention paths, the decoder rounds query widths up
to one of a small number of common sizes. With a chunk width of 512, for
example, both 113 and 146 rows can run as 171 rows. Padding rows come after
the real rows, so real queries cannot see them. Only results for the real rows
are returned, and the valid KV length advances only by the actual number of
input rows. Decoders with recurrent or convolutional state, and inputs that
cannot safely be padded along the query axis, keep the original width.

The trade-off is a limited amount of extra computation for a more stable set
of shapes. To choose a chunk width for your workload, measure time to first
token, peak memory, and the number of kernel recompilations after warmup.

## Related reading

- [[performance/Continuous Batching]]
- [[performance/Performance Engineering Playbook]]
- [[execution/CUDA Execution Provider]]
- [[metadata/Metadata Driven Runtime]]
