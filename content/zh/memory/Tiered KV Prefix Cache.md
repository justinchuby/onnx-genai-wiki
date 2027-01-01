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
lang: zh-CN
created: 2026-12-15
updated: 2026-12-29
---

# Tiered KV Prefix Cache

> [!summary] 回答的问题
> 长系统提示词与多轮对话前缀如何跨请求、甚至跨进程重启复用 KV 与混合架构 recurrent 状态，同时通过异步后台落盘、帧完整性校验、有界读取与受限目录访问保障健壮性？

## 一、内存中两套互补的前缀缓存机制

`nxrt-kv` 提供两套定位不同、互不替代的前缀复用原语：

| 原语 | 源码位置 | 组织方式 | 适用场景 |
|---|---|---|---|
| `PrefixCache` | `crates/nxrt-kv/src/prefix_cache.rs` | 进程内 radix trie（节点独立保存 `PageTable` 物理 `PageId` 与不透明 snapshot，分别经 `lookup`/`lookup_shared` 与 `lookup_snapshot` 查询；后者选中最深 snapshot 后再尝试 downcast） | 同一进程内在线共享物理页（CoW `ref_count > 1`），或按任意 token 边界挂载与检索状态快照 |
| `TieredPrefixStore` | `crates/nxrt-kv/src/tiered_prefix_store.rs` | 内容寻址 SHA-256 分块链（RAM 热层 + SSD 冷层，附带精确边界 recurrent sidecar） | 大容量两层缓存、跨会话按序列化字节块复用、以及服务重启后的热前缀恢复 |

下文重点剖析 `TieredPrefixStore` 的设计、数据布局与落盘约束。

### 同一路径下更新权重

Native 解码器使用磁盘缓存时，在加载阶段计算一次完整内容标识。普通 ONNX 模型
会覆盖外部权重声明的字节范围，以及解码元数据、分词器和精度。已封装的预处理产物
复用其来源和产物标识。另有执行标识时，打包方式和 K/V 存储类型也参与分区。

例如，只替换 `embedding.bin` 中一行权重，主图文件和形状都没变，新模型也不能复用
旧的 6 行前缀。重新加载旧权重后，只要块还未被淘汰，就可以再次命中。升级后旧命名空间
中的块会自然失效。只开 RAM 缓存且关闭会话文件时，无需为前缀复用扫描权重。
磁盘缓存和导出会话各自独立授权。参见[配置与复现实验](../../docs/state/NATIVE_SESSION_STATE.md#reusing-blocks-across-model-loads)。

## 二、为什么采用“固定宽度 + 链式 SHA-256”分块

直接拿整段 token 序列做哈希只能命中完全相同的 prompt；逐 token 建盘上索引又会产生海量小文件。
`compute_prefix_block_chain` 采用固定块宽（默认 `DEFAULT_PREFIX_BLOCK_TOKENS = 256` tokens，
通过 `TieredPrefixConfig::block_tokens` 配置；`TieredPrefixStore::open` 以 `.max(1)` 下限保护，
直接调用 `compute_prefix_block_chain` 传入 `block_tokens == 0` 时返回空链）将 prompt 切分为若干整块：

1. **刻意保留至少 1 个尾部 token**：完整块数为 `(tokens.len() - 1) / block_tokens`
   （当 `tokens.len() <= block_tokens` 时返回空链），保证调用方在命中后仍至少留有 1 个后缀
   token 用于前向计算出最终 logits。
2. **链式哈希绑定完整上下文**：第 `i` 块的 `PrefixBlockHash`（32 字节）由以下字段顺序
   SHA-256 得到：
   ```text
   SHA-256(
       "nxrt-tiered-prefix-v1"
       || u64_le(namespace.len())
       || namespace
       || u64_le(block_tokens)
       || parent_hash          // 块 0 为 32 字节全 0；后续块为块 i-1 的摘要
       || token[i*B]..token[(i+1)*B]   // 每个 u32 按小端编码
   )
   ```
   `TieredPrefixStore` 本身不直接编码模型或精度信息，而是依赖调用方把模型、量化、KV dtype
   与 conditioning 身份编码进 `namespace`。在 SHA-256 抗碰撞前提下，不同 `namespace`、不同
   `block_tokens` 或在更早位置分叉的前缀都会得到不同摘要，无需单独维护盘上前缀树。
3. **按需查找可恢复的前缀**。调用 `store.prefix_candidates(&chain, min_tokens, sig)`，
   传入从短到长的块链和本地可复用的行数。迭代器从最长的块开始，每个候选只调用一次
   `get`，核对长度和要求的 sidecar 签名，只返回比本地更长的块。仅需第一个存储命中时用
   `.next()`。实际恢复时，解码器还要核对每个状态张量的归属、类型和形状。

   例如 13 个 token 的请求有 3、6、9、12 四个检查点。即使文件校验通过，12 和 9
   也可能把递归状态放错了位置。若拒绝后原状态完好，释放当前 pin，再尝试 6。恢复成功
   就停止，不读取 3。此时 SSD 命中 3 次，累计恢复 6 行。只有本轮成功提交，其他会话
   才能看到本轮生成的新检查点。参见 [Rust 示例](../../docs/state/NATIVE_SESSION_STATE.md#when-a-stored-block-cannot-be-restored)。

## 三、两层读写路径与异步后台落盘

```mermaid
flowchart LR
    PUT[put hash, block, Host lease] --> RAM[RAM hot tier<br/>bounded LRU map]
    PUT -- try_send non-blocking --> QUEUE[pending map + sync_channel<br/>cap=64+1 · max_pending_write_bytes]
    HINT[One cancellable prefetch] -. idle only .-> QUEUE
    QUEUE --> BG[nxrt-kv-ssd-writer thread<br/>sidecar first, then .nxkv]
    BG --> SSD[SSD cold tier<br/>&lt;root&gt;/&lt;hex0..2&gt;/&lt;hash&gt;.nxkv<br/>_recurrent_sidecars/&lt;sig&gt;/&lt;hash&gt;.nxrec]

    GET[get hash] --> RAM
    GET -. miss .-> QUEUE
    GET -. miss .-> SSD
    SSD -- sync read, verify & promote --> RAM
```

- **共享内存额度**。打开 store 时传入 Host governor 和 holder。
  `put` 接收编码时取得的 `KvCache` 租约，核实来源、层级、用途、持有者和字节数。
  RAM、后台写入和读取者共享一个 `TieredPrefixPin` 的底层数据。最后一个持有者
  释放时才归还额度。Host 内存紧张时按 LRU 回收只剩 RAM 缓存持有的条目。
- **写入**。RAM 按 `ram_max_bytes` 保留最近使用的块，统计 KV 和可选 sidecar 的
  载荷字节，不含帧头。单块超过限额或限额为 0 时跳过 RAM。SSD 启用且单块载荷
  不超过 `ssd_max_bytes` 时，只有尚未落盘、也未排队的块才会尝试异步写入。
  `max_pending_write_bytes` 默认为 1 GiB。超过此上限或 `try_send` 失败时，
  放弃本次写入、撤销相应的 pending 记账并递增 `ssd_writes_dropped`。
  通道在原来的 64 个位置上增加一个位置，最多容纳一个预取请求。
- **读取**。`get` 依次查询 RAM、待写块和 SSD。要求 sidecar 时核对签名。
  待写块和校验通过的 SSD 块可回填 RAM。SSD 恢复先读取两个帧头，再为合计载荷申请
  Host 额度。额度不足时递增 `read_admission_misses`，保留磁盘文件，允许
  `prefix_candidates` 继续尝试较短前缀。
- **异步预热**。调用方用 `prefetch(hash, max_bytes)` 显式请求预热冷块的系统页缓存，
  并在仍需要预取时保留返回的句柄。主文件与 sidecar 共用一个读取上限，计入帧头，
  取调用方预算、索引大小、SSD 限额和 4 GiB 中的最小值。忙碌时直接跳过。
  释放句柄、前台 SSD 读写、`flush` 或 Host 压力可取消预取。后台线程在每次最多
  64 KiB 的读取之间检查取消信号。`prefetched_bytes` 记录实际读取字节，含取消前
  完成的部分。预热不会把数据发布到 RAM，也不替代正常读取时的完整性校验。

## 四、混合架构 Recurrent Sidecar 与单文件原子发布 + 读时配对校验

纯 Transformer 只需恢复 KV tensor，而包含 Gated DeltaNet、CausalConv 或 PLE 等状态的混合
架构还必须在精确的块边界同时恢复 recurrent state。

`TieredPrefixBlock` 通过可选字段 `recurrent_sidecar: Option<Vec<u8>>` 与 `sidecar_sig: String`
承载该状态：

- **磁盘分片布局**：
  - 主 KV 块：`<root>/<hex[0..2]>/<hash>.nxkv`（根目录下单层 256 路十六进制分片目录，避免单目录条目过多）。
  - 配对 sidecar：`<root>/_recurrent_sidecars/<sanitized_sig>/<hash>.nxrec`（`sanitize_sig`
    仅保留 ASCII 字母、数字、`_`、`-`，最长 48 字符，空串退化为 `"default"`；清洗后的路径名
    不保证一对一唯一映射原始签名）。
- **两版本帧格式与完整性校验（信任缓存写入方）**：
  - Sidecar 帧（`SIDECAR_MAGIC = b"NXRECS02"`，56 字节头）：
    `magic(8) || u64_le(token_len) || u64_le(payload_len) || frame_sha256(32) || payload`，
    其中 `frame_sha256` 对 `magic || expected_block_hash || u64_le(token_len) || u64_le(payload_len) || payload`
    取 SHA-256。
  - 主 KV 帧（`BLOCK_MAGIC = b"NXKVBLK3"`，88 字节头）：
    `magic(8) || u64_le(token_len) || u64_le(payload_len) || frame_sha256(32) || paired_sidecar_sha256(32) || payload`，
    其中 `frame_sha256` 对 `magic || expected_block_hash || u64_le(token_len) || u64_le(payload_len) || paired_sidecar_sha256 || payload`
    取 SHA-256（无 sidecar 时 `paired_sidecar_sha256` 为 32 字节全 0）。
  - 这些摘要均为**无密钥 SHA-256 校验和**（面向可信缓存写入方）：可可靠检测磁盘位翻转、
    截断、头部字段损坏、未重算摘要的跨 hash 换文件以及 sidecar generation 错配；但无法防御
    拥有缓存目录写权限且重新计算整个帧摘要的恶意改写者（此类威胁依赖目录权限隔离）。
- **单文件原子发布（非双文件原子事务）**：`writer_loop` 先以 `write_framed_atomic` 发布
  `.nxrec`（若失败则跳过主块写入），再把该 sidecar 摘要写入 `.nxkv` 头部并单独发布 `.nxkv`。
  两个文件分别经 `temp -> sync_all -> rename` 发布（不做父目录 fsync；若 `.nxrec` 成功而
  `.nxkv` 失败，不会回滚已发布的 `.nxrec`，而是留待后续或重启时作为孤立文件清理）。无论成功
  还是失败，worker 都会清除 `pending` 记账；仅在发布成功后才更新 `ssd` 索引（按含帧头的实际
  磁盘字节记账）并按 `ssd_max_bytes` 触发 LRU 淘汰。
- **读时配对规则与签名分支**：
  - `require_sidecar_sig = None` 时，SSD 读取使用索引记录的 `entry.sidecar_rel`，返回块的
    `sidecar_sig` 为空字符串。
  - `require_sidecar_sig = Some(sig)` 时，SSD 按清洗后的 `sidecar_rel_path(sig, hash)` 定位
    sidecar（成功时返回调用方传入的原始 `sig`）：
    - 若目标路径不存在或不是普通文件，`get` 仅递增 `misses`；只有当该索引条目的自有
      `entry.sidecar_rel` 也已丢失时，才移除索引并尝试删除 `.nxkv`。
    - 若目标路径恰好存在一个普通文件但校验失败（例如旧 generation 或不匹配的 sidecar），
      `read_ssd_block` 返回错误，触发通用损坏处理路径——同时递增 `corrupt_rejections` 与
      `misses`，移除索引并尝试删除索引记录的 `.nxkv` 与 `sidecar_rel`。
  - `read_ssd_block` 严格校对承诺：`paired_sidecar_sha256` 全 0 时不得附带 sidecar；非 0 时
    必须存在 sidecar、二者 `token_len` 相等且 `.nxrec` 摘要精确等于 `paired_sidecar_sha256`。

## 五、落盘安全与健壮性边界

1. **受限目录句柄与平台差异**：
   - **跨平台公共基线**：所有 SSD 读写、扫描、预热与删除均通过 `cap_std::fs::Dir` 句柄上的
     相对路径执行；临时文件使用 `create_new(true)` 独占创建（`<name>.tmp.<pid>.<seq>`，
     失败时 best-effort 清理）；打开已有文件后在句柄上校验 `meta.file_type().is_file()`。
   - **Unix 额外加固**：`open_confined_cache_root` 以 `O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK`
     打开根目录（末级路径组件不跟随符号链接；不存在时以 `0o700` 创建），并在已打开的 fd 上
     验证 `meta.uid() == geteuid()` 且 `mode & 0o022 == 0`；常规读与临时写分别附加
     `O_NOFOLLOW | O_NONBLOCK` 与 `0o600` 权限，避免跟随末级符号链接或在 FIFO 上阻塞。
   - **非 Unix 平台**：通过路径 `symlink_metadata` 检查或 `create_dir_all` 后再调用
     `Dir::open_ambient_dir`，不具备同等的无 TOCTOU 窗口、`O_NOFOLLOW`/`O_NONBLOCK` 或
     `uid`/`0o022` 权限校验。
2. **有界单帧读取与尾部探测**：`open_frame` 对单个帧的声明载荷实施
   `min(ssd_max_bytes, MAX_SINGLE_FRAME_BYTES)`（`4 GiB`）上限，检查整数转换与
   `header_len + payload_len == meta.len()`，经 `Vec::try_reserve_exact` 失败安全预留，并在
   `read_exact` 后再探测 1 字节拒绝 EOF 处可见的多余尾部字节。该上限约束单个被读取帧的载荷
   分配（写入路径不额外施加 4 GiB 限制）。并发读取的 KV 和 sidecar 载荷还要共同满足 Host 额度。
3. **重启扫描与 best-effort 孤立 sidecar 清理**：`TieredPrefixStore::open` 通过
   `scan_existing_ssd_dir` 扫描非符号链接的 2 位十六进制分片目录与 `_recurrent_sidecars`
   下的普通文件，跳过文件名含 `.tmp.` 的暂存文件。扫描仅按文件名重建候选配对（不解析帧内容，
   同一 hash 若在多个 sig 目录下存在多个 sidecar 仅保留最后扫描到的候选），并用 `.nxkv` 的
   `mtime` 初始化淘汰顺序（运行期改用进程内访问时序），超限时按最旧顺序成对尝试删除 `.nxkv`
   及关联 `.nxrec`。启动扫描结束时，对未匹配到 `.nxkv` 且满足
   `scan_start_ms.saturating_sub(sidecar_mtime_ms) > ORPHAN_SIDECAR_GRACE_SECS * 1000`
   （`60` 秒；缺失或早于 epoch 的 `mtime` 记为 `0`，未来时间戳年龄为 `0`）的残留 sidecar 做
   best-effort 删除（删除前不再复查 `.nxkv`），用以降低与并发写入者竞态的概率，而非提供强并发
   回收保证。

## 正式来源

- [`tiered_prefix_store.rs`](../../crates/nxrt-kv/src/tiered_prefix_store.rs)
- [`prefix_cache.rs`](../../crates/nxrt-kv/src/prefix_cache.rs)

## 相关笔记

- [[memory/Virtual Memory for KV Cache]]
- [[memory/Memory Management for Beginners]]
- [[performance/Chunked Prefill]]
- [[architecture/Turn Transaction Lifecycle]]
