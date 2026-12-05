# Changelog

All notable changes to `nearai-antigravity` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.1] - 2026-12-05

### Added
- **Transient Overload Retries (`--max-retries`, default `3`):** `pro exec` / `nearai-agent-runner` now retries HTTP `429`/`502`/`503`/`504` with bounded exponential backoff + jitter (honoring `Retry-After` up to 30s) on both standard HTTP and `--e2ee` paths.
- **Reasoning Effort & Output Controls:** Added `--reasoning-effort none|low|medium|high` (with automatic strip-and-retry once if rejected with HTTP 400) and `--max-tokens` to `pro exec`.

### Fixed
- **Combined Inputs (`--prompt` + `--file` + `stdin`):** Piped `stdin` is no longer ignored when `--prompt` is passed, and `--file` no longer overwrites `--prompt`; all supplied inputs are cleanly combined.
- **Empty-Output & SSE Error Guard:** `pro exec` now detects upstream SSE `"error"` payloads, distinguishes `--timeout` vs. `byte_limit`, and exits non-zero with `finish_reason` and `reasoning_chars` instead of silently exiting `0` on empty responses.
- **Long-Reasoning Timeouts & Skill Chunking:** Bumped default `pro exec --timeout` to `300s`, tuned `bin/nearai-run-*` timeout presets (`180s`–`360s`), and documented empirical 30k–45k char chunking and `--reasoning-effort low` guidance across skills.

## [1.2.0] - 2026-12-05

### Added
- **Dynamic Model-Skill Routing (`pro exec` / `nearai-agent-runner`):** Added `--profile <name> [--tier pro|flash|flash_lite]`, `--budget cheap|balanced|frontier`, `--tee`, `--min-context <N>`, and `--list-models [--sort ...] [--search ...] [--json]` so any skill or agent can dynamically pair with any model in NEAR AI's live catalog without hardcoded lock-in.
- **4 Cost-Saving Direct-CLI Skills:** Added `nearai-compress` (context shielding / large log & diff summarization), `nearai-testgen` (unit test & edge-case scaffolding), `nearai-review` (fast diff / pre-PR code review), and `nearai-bulk` (docstrings, structured extraction, commit/PR drafts, batch triage).
- **Explicit `nearai-frontier` Subagent:** Added a dedicated heavyweight reasoning / second-opinion subagent (`openai/gpt-6.2-sol` / `--budget frontier`).
- **Zero-Flag Human Convenience Wrappers (`bin/`):** `pro setup` now generates (and `pro uninstall` cleans up) `nearai-run-cheap`, `nearai-run-tee`, `nearai-run-workhorse`, `nearai-run-frontier`, and `nearai-models`.

### Changed
- **Re-tiered `nearai-general` & Upgraded `nearai-deepseek` to TEE:** Pointed `nearai-general` at ultra-cheap 1M-context TEE `z-ai/glm-5.3-flash` (`--budget cheap`), upgraded `nearai-deepseek` to hardware-attested TEE `deepseek-ai/DeepSeek-V4.1-Flash-1017` (same price as non-TEE), updated `pro recommend` with `compress`/`testgen`/`review`/`bulk`/`frontier` domains, and added the Cost-Preservation Rule to `AGENTS.md` to avoid double-hop frontier wrapper overhead.

## [1.1.1] - 2026-12-05

### Fixed
- **Plugin & Starter Profile Model Alignment:** Synced remaining `anthropic/claude-sonnet-4-5` and `openai/gpt-5.6-sol` references in `STARTER_PROFILES`, `render_agents_rules()`, `render_delegation_skill()`, `render_refactor_skill()`, `pro benchmark`, and `pro recommend` to `anthropic/claude-sonnet-5-5`, `openai/gpt-6.2-sol`, and `openai/gpt-6.2-astra`.
- **Documentation Polish:** Replaced remaining legacy `Near_AI` directory references in `README.md` and `UserGuide.md` with `nearai-antigravity` and updated the test count.

## [1.1.0] - 2026-12-05

### Added
- **Opt-in E2EE v4 Support (`[e2ee]` extra):** Added optional `verifiers/e2ee.py` transport adapter backed by `nearai-inference-sdk>=0.4.0` (Python 3.12+), keeping core `nearai_agy.py` stdlib-only. Pass `--e2ee` (or set `"e2ee": true` in a profile) on `run`, `pro exec`, or `smoke-test` to transparently encrypt full request/response bodies and SSE streams to NEAR-hosted TEE enclaves.
- **Live `smoke-test` Subcommand:** Added `./nearai_agy.py smoke-test` to validate context-budget config, SSE streaming, and tool-calling end-to-end through `GatewayProxy` (with optional `--e2ee`).
- **Opt-in Proxy Debug Logging:** Added `--debug-proxy` / `--proxy-log <file>` (and `NEARAI_PROXY_DEBUG=1` / `NEARAI_PROXY_LOG`) for secret-redacted JSONL request/error diagnostics in `GatewayProxy`.
- **GPT-6.2 & Updated Catalog Models:** Added `openai/gpt-6.2-astra` and `openai/gpt-6.2-sol` to `profiles/frontier.json` and `nearai-general`, and replaced retired `anthropic/claude-sonnet-4-5` / `google/gemini-3.5-flash` with `anthropic/claude-sonnet-5-5` / `google/gemini-3.8-flash`.

### Fixed
- **Zero-Token Context Budget Crash (`ErrNoMessagesFit`):** Clamped `maxOutputTokens` below `maxTokens` in `sync_custom_models()` / `sync_jetski_state()` and flagged zero-budget entries in `validate_custom_models_configured()` (fixing `z-ai/glm-5.3-flash`, which reported `max_output == context_length`).
- **`GatewayProxy` SSE Buffering & Effort Retry:** Switched SSE forwarding from blocking `resp.read(4096)` to immediate `resp.read1(4096)` flushing, and added automatic HTTP 400 `reasoning_effort` strip/inject retry with per-session model caching.
- **Profile Reliability (`lite` & `qwen`):** Enforced `tools_only: true` in `profiles/qwen.json` (dropping `Qwen/Qwen3-VL-30B-A3B-Instruct`, which fails tool calling) and set explicit default model/tiers in `profiles/lite.json` (`openai/gpt-5-nano`).
- **`pro exec` Reasoning Streams:** Increased default timeout to 120s, handled `reasoning_content` deltas (`--show-reasoning`), and improved token accounting.

## [1.0.0] - 2026-11-25

Initial public release.

### Added
- **Unified Antigravity Engine (`nearai_agy.py`):** Zero-dependency Python 3.9+ stdlib CLI supporting **Antigravity CLI (`agy`)**, **Antigravity IDE**, and **Antigravity Desktop App** (`--target cli|ide|app`, `--all-targets`, and `--isolated` side-by-side Electron windows).
- **Curated Profiles & 32-Slot Accounting:** Five starter profiles (`private`, `frontier`, `anthropic`, `qwen`, `lite`) with automatic non-chat filtering, live request/tool-calling probes, and exact 32-slot tier planning (`plan_slots`).
- **Automatic Context Budget Sync:** Atomic `settings.json` and `jetski_state.pbtxt` `customModels` synchronization with `.bak` backups to prevent `ErrNoMessagesFit`.
- **Hardened Loopback `GatewayProxy`:** Ephemeral `127.0.0.1` proxy with constant-time session-token authentication, bounded concurrency (`BoundedSemaphore`), bounded request/upstream/SSE reads, redirect blocking, path-traversal rejection, and strict recursive `reasoning_effort` stripping for `anthropic/*`.
- **Method 2 "Agy Pro" Hybrid Plugin (`pro setup`):** Installs a native Antigravity plugin with 5 specialist NEAR AI subagents (`nearai-private`, `nearai-uncensored`, `nearai-claude`, `nearai-deepseek`, `nearai-general`), companion skills, usage ledger (`pro ledger`), empirical benchmark suite (`pro benchmark`), and task recommender (`pro recommend`).
- **Fail-Closed Attestation & Optional Cryptographic Verifiers:** Evidence collector (`attestation_evidence.py`) plus opt-in Intel TDX (`dcap-qvl`), NVIDIA NRAS GPU JWT, OHTTP Ed25519, and exact-byte `/v1/signature/{chat_id}` verifiers (`verifiers/`). Enforces fail-closed preflight on `attestation_required` profiles (`--allow-unverified` explicit override).
- **Packaging & CI:** PEP 621 `pyproject.toml` (`nearai-agy` console entry point and `[verifiers]` extra), GitHub Actions matrix across Python `3.10–3.13`, and automated secret/path hygiene tests.
