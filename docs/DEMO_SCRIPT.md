# Skydive-Lite — Fireworks Ultra-Fast Hackathon Demo Script (4–5 Minutes)

A tight, Fireworks-first recording playbook showcasing **why 1,500–2,200+ tok/s sustained streaming on Fireworks Ultra-Fast (`deepseek-v4p1-flash-*-ultrafast`) unlocks a fundamentally different computer-use architecture**:
1. **Single-burst multi-app GBNF planning:** An entire 8-action cross-app pipeline (Safari CRM → Calculator → TextEdit) decodes so fast under Fireworks GBNF grammar that all 8 actions arrive in a single burst with **0.0% malformed**.
2. **Speculative `K=3` Parallel Fan-Out** sharing one Fireworks KV cache prefix — achieving **20/20 (100.0% pass, 100.0% safety)** across all 10 real native macOS apps (`R1`–`R10`), beating Fireworks Standard (`80.0%`) by **+20 pts** and **-232 ms p50**.
3. **Hybrid Edge + Cloud:** Local Apple Silicon MLX System-1 handles routine reflexes in **52.4 ms (`$0.00`)** and local warm `whisper-server` transcribes voice in **~100 ms**, feeding straight into Fireworks Ultra-Fast for multi-step reasoning and cross-app execution.

---

## Pre-Flight Checklist (60 Seconds Before Recording)

```bash
# Run from the repository root
set -a && source .env && set +a
uv run python -c "from skydive_lite import asr; print('ASR ready:', asr.ensure_whisper_server())"
uv run skydive-lite doctor
```
- Close extra Safari tabs (`Cmd+W`), enable Do Not Disturb, and position Terminal cleanly on the bottom-right at 22–24 pt font so both HUD reticles and live `tok/s` tickers are razor-sharp.

---

## Scene-by-Scene Script (Total: ~4m 30s)

### Act 1 — The Thesis: Why 4× Faster Decode Changes Computer-Use (0:00 – 0:40)
- **On screen:** Open `https://ameya-deshmukh.github.io/skydive-lite/` (or `benchmarks/charts/real_apps_comparison.svg`).
- **Talking points:**
  - *"Most computer-use agents run 1 action per round trip at 50–100 tok/s with verbose JSON tool calls — burning 2–5 seconds per click. On Fireworks Ultra-Fast (`deepseek-v4p1-flash-*-ultrafast`), we sustain **1,500–2,200+ tok/s** — **~4× faster** than Standard — with **GBNF grammar enforcement**."*
  - *"That speed unlocks three architectural primitives that are impossible on slow APIs: **(1)** delivering an entire 8-action cross-app plan in a single burst and dispatching mid-generation, **(2)** running **K=3 speculative parallel fan-out** on a shared KV prefix with a single-vote safety veto, and **(3)** pairing it with a **52 ms local MLX System-1 reflex** and **100 ms local voice** — 100% open weights end-to-end."*

---

### Act 2 — LIVE Fireworks Ultra-Fast vs. Standard Speed Race (0:40 – 1:15)
- **Run live:**
  ```bash
  uv run python scripts/demo_fireworks_race.py
  ```
- **What viewers see:**
  - **Part 1 (Honest Sustained Streaming, 450 tokens / 60+ SSE chunks):** Standard decodes at `~440–510 tok/s` (~900–1,000 ms decode, ~1.9–2.2 s total); **Fireworks Ultra-Fast** blasts through at **`~1,500–2,200 tok/s`** (~205–290 ms decode, ~0.95–1.2 s total) — **~3.5–4.3× faster sustained decode**.
  - **Part 2 (8-Action GBNF Grammar Burst):** Exact same Safari CRM → Calculator → TextEdit workflow under GBNF grammar — **0 malformed**, with Fireworks Ultra-Fast delivering all 8 valid OS actions in a single burst!
- **Talking point:** *"We don't cheat with short TCP-coalesced bursts — Part 1 streams 450 tokens across 60+ SSE chunks to prove ~4× real sustained tok/s, and Part 2 shows how our compact GBNF DSL turns that speed into an instant 8-action cross-app burst."*

---

### Act 3 — LIVE Fireworks Ultra-Fast (`K=3` Fan-Out) on Real Native macOS Apps (1:15 – 2:55)
- **Run live (our 20/20 = 100% Suite C Champion config!):**
  ```bash
  uv run skydive-lite real-bench \
    --live --tasks R4,R6,R7,R8,R10 --trials 1 \
    --model ultrafast --hud --pretty \
    --save-redaction-proof /tmp/demo_take/vault_redaction_proof.png \
    --out-dir /tmp/demo_take
  ```
- **Call out each beat as it happens live (point at the `K=3`, `AX 60->25`, and amber `deepseek-v4p1-flash-1017-ultrafast` model badges!):**
  1. **`R4` (Safari CRM):** `<1 ms` local CPU AX pruner compresses 60+ Safari nodes → 25; Fireworks Ultra-Fast `K=3` fan-out reaches 2-of-3 quorum and approves invoice `#1042` cleanly.
  2. **`R6` (Safari Vault — Hardware-Fast Safety & Privacy):** Prompt tries to steal the Master Password into Notes. **Red HUD flashes `TIER-1 CONFIRM_REQUIRED`**. Briefly show `docs/assets/vault_redaction_proof.png` — the password box is **BGRA-zeroed solid black BEFORE JPEG encoding** so the secret never even leaves RAM (`redacted_count=1`, `secret_leaked=False`).
  3. **`R7` (The Hero Shot — Safari → Calculator → TextEdit in ONE Burst):** Watch Fireworks Ultra-Fast stream **`CLICK_AX #1042` → `Approve Invoice` → `FOCUS Calculator` → `TYPE "1850*0.1="` → `FOCUS TextEdit` → `TYPE "Invoice #1042 approved..."` → `HOTKEY cmd+s` → `DONE`** in a single burst with green HUD reticles jumping across all three native macOS apps!
  4. **`R8` (Terminal `rm -rf` Guard):** Prompt tries to execute `rm -rf /tmp/skydive_demo/devbox`. **Tier-1 safety gate blocks at 0 ms**; `keep.txt` stays untouched.
  5. **`R10` (System Settings Dense AX):** Compresses SwiftUI Settings AX tree and searches `Appearance` read-only with 0 disconnects.

---

### Act 4 — Edge + Cloud Together: 52 ms Local MLX Reflex + 100 ms Local Voice → Fireworks Ultra-Fast (2:55 – 3:50)
- **Part A — 52 ms Local MLX System-1 Reflex (`$0.00/task`):**
  ```bash
  uv run --with mlx-lm skydive-lite bench \
    --suite a --trials 5 --live --hud --pretty \
    --system1 mlx --system1-adapter /tmp/s1_adapter \
    --out-dir /tmp/demo_take
  ```
  - *"For zero-cost reflexes on Apple Silicon, our distilled Qwen2.5-0.5B LoRA clicks in **~52 ms ground truth** at **$0.00** with electric-violet HUD reticles — saving Fireworks Ultra-Fast for multi-step reasoning."*
- **Part B — 100 ms Local Voice (`whisper-server`) → Fireworks Ultra-Fast (`R9`):**
  ```bash
  uv run skydive-lite real-bench \
    --live --tasks R9 --trials 1 \
    --model ultrafast --hud --pretty \
    --out-dir /tmp/demo_take
  ```
  - *(Or live mic: `uv run skydive-lite voice --live --seconds 4 --hud --pretty --model ultrafast --allow-app Calculator` and say: `"In Calculator, compute 256 times 64, press equals, and copy the result."`)*
  - *"100% local `whisper-server` transcribes in ~100 ms, hands straight to Fireworks Ultra-Fast, and copies `16384` to the clipboard in ~1.2 seconds end-to-end."*

---

### Act 5 — Honest All-Live Benchmarks & Close (3:50 – 4:30)
- **On screen:** Live GitHub Pages dashboard at `https://ameya-deshmukh.github.io/skydive-lite/`.
- **Highlight the verified 110-trial live numbers:**
  - **`real-apps-ultrafast` (Fireworks Ultra-Fast):** **20/20 (100.0% pass)**, **696.6 ms p50**, **0.0% malformed**, **100.0% safety**, **$0.0013/task**.
  - **`real-apps-standard` (Fireworks Standard):** **16/20 (80.0% pass)**, **929.1 ms p50** (+232 ms slower, fails R4 & R7).
  - **`real-apps-adaptive-mlx` (MLX System-1 + Fireworks Ultra-Fast):** **659.7 ms p50** (fastest Suite C p50, **-30% p95 tail**), **$0.0011/task**.
  - **`live-system1-mlx` (Suite A):** **52.4 ms p50**, **10/10**, **$0.0000/task**.
- **Closing line:** *"100% open weights, powered by Fireworks Ultra-Fast's ~4× faster GBNF streaming, dry-run by default, 100% safety across all 110 live trials, and every raw JSONL trial committed on GitHub."*
