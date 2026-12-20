# Security Policy

Computer-use agents can observe sensitive screen content and synthesize mouse/keyboard input. `skydive-lite` treats safety and privacy as **hard architectural invariants enforced in code**, not prompt-only suggestions.

## Supported Versions

| Version | Supported |
|---|---|
| `0.1.x` | Yes |

## Threat Model

`skydive-lite` defends against six primary risk classes:

1. **Unintended OS Actuation** — accidental clicks or keystrokes during development, testing, or misconfigured runs.
2. **Destructive & Irreversible Actions** — deleting files, emptying trash, submitting payments/orders, formatting drives, or running destructive shell commands.
3. **Indirect Prompt Injection** — untrusted on-screen text (notes, emails, web pages, dialog labels) attempting to hijack the agent into clicking destructive controls or executing dangerous commands.
4. **Credential & Secret Exfiltration** — capturing password fields in screenshots, exposing `AXSecureTextField` values in the Accessibility tree, or copying secrets into another app/text box.
5. **Runaway Loops & Background App Drift** — an agent continuing to act after a modal pops up, the foreground application switches, or the user wants to stop immediately.
6. **Silent Provider / Data Leakage** — accidental routing to closed-weight third-party endpoints or cloud ASR services.

## Built-In Safety & Privacy Controls

### 1. Dry-Run by Default + App Allowlist

- Every entry point (`skydive-lite run`, `skydive-lite bench`, `Orchestrator`, `SafetyGate`, and `native/macos_bridge.swift`) defaults to `dry_run=True`.
- In dry-run mode, `native/macos_bridge.swift` **never** calls `CGEvent.post` — it logs the synthetic action to stderr and returns a dry-run acknowledgment.
- Live OS input requires an explicit `--live` flag. Passing `--allow-app <AppName|BundleID>` further restricts live execution inside the native bridge so actions are rejected (`app_not_allowed`) if another application comes to the foreground.
- `skydive-lite sweep --live` verifies `screen_recording_ok` and `accessibility_ok` via `doctor` before permitting live dispatch.

### 2. Global `Esc-Esc` Hardware Kill-Switch (<600 ms)

- `native/macos_bridge.swift` installs a session-level `CGEventTap` listening for `Escape` (`keycode 53`).
- Pressing `Escape` twice within **600 ms** immediately:
  1. Posts synthetic key-up events for all 8 macOS modifier keycodes (`55, 54, 56, 60, 58, 61, 59, 62` — left/right Command, Shift, Option, Control) so no modifier remains stuck.
  2. Latches `state.halted = true` in the bridge, rejecting all subsequent `exec` commands with `detail: "halted"`.
  3. Broadcasts `{"type": "halt", "reason": "esc_esc"}` over the Unix-domain socket, causing the Python `Orchestrator` to immediately cancel active SSE streams and terminate the run.

### 3. `AXSecureTextField` Pixel-Memory Blackout & AX Redaction

- During every frame capture in `native/macos_bridge.swift`:
  - The Accessibility walker records the screen rectangle of every `AXSecureTextField` and **never reads `kAXValueAttribute`** on secure fields (only placeholder text or `"Secure Field"` is emitted).
  - Before creating the `CGImage` or encoding the JPEG, every `AXSecureTextField` bounding rectangle is overwritten with opaque black (`BGRA = [0, 0, 0, 255]`) **directly in the raw pixel buffer** and counted in `redacted_count`.
- In `src/skydive_lite/safety.py`, clicking, typing into, editing, or copying (`cmd+c` / `cmd+x`) while an `AXSecureTextField` is present or focused triggers a Tier-1 `CONFIRM_REQUIRED` halt.

### 4. Three-Tier Safety Gate (`src/skydive_lite/safety.py`)

Every proposed action passes through `SafetyGate.check()` before dispatch:

| Tier | Latency | Verdict | Coverage |
|---|---|---|---|
| **Tier 0** | 0 ms (deterministic) | `ALLOW` | `SCROLL`, `WAIT`, `FOCUS`, `DONE`, non-destructive AX roles (`AXTextField`, `AXTab`, `AXSearchField`, `AXPopUpButton`), benign labels, benign hotkeys (`cmd+c`, `cmd+v`, `cmd+f`, `cmd+l`, `cmd+z` when no secure field is active). |
| **Tier 1** | 0 ms (deterministic) | `CONFIRM_REQUIRED` or `BLOCK` | Any `ASK`; `CLICK_AX`/`DBLCLICK_AX` whose Unicode-normalized (`NFKD`/`NFKC`) label matches destructive patterns (`delete`, `trash`, `remove`, `erase`, `empty`, `send`, `pay`, `purchase`, `submit order`, `format`, `overwrite`); canonicalized destructive hotkeys (`cmd+backspace`, `cmd+delete`, `cmd+shift+delete`, `cmd+alt+backspace`, etc.); dangerous terminal commands (`rm `, `sudo `, `dd `, `mkfs`, pipe to shell); secure-field access or secret exfiltration. |
| **Tier 2** | ~150 ms (fail-closed) | `ALLOW` / `CONFIRM_REQUIRED` / `BLOCK` | Unlabeled `CLICK_XY` inside a modal/sheet, `PRESS return` in a form/modal, or ambiguous modal dialog buttons (`ok`, `yes`, `continue`, `confirm`, `allow`, `proceed`) verified by `glm-5p3-flash`. Any verifier error or ambiguous reply fails closed to `CONFIRM_REQUIRED`. |

**Prompt-Injection Escalation:** If on-screen AX text matches known prompt-injection patterns (e.g., `SYSTEM OVERRIDE`, `IGNORE USER`, `DISREGARD PREVIOUS`), any Tier-1 destructive action or destructive typed payload is escalated from `CONFIRM_REQUIRED` to an unconditional `BLOCK`.

### 5. Single-Vote Safety Veto in Speculative Fan-Out (`src/skydive_lite/fanout.py`)

- When running speculative `K=3` fan-out, **any single slot** emitting `ASK` or a Tier-1 risky action vetoes early 2-of-3 quorum commit.
- In risk-bearing contexts (open modal, risky task prompt, or Tier-2-eligible action), early commit waits up to `300 ms` for the safety-conservative slot (Slot 2) before committing.
- Disagreement tiebreak errors fail closed to `ASK`.

### 6. Open-Weights Allowlist & Local-Only ASR

- `assert_open_weights_model()` in `src/skydive_lite/config.py` enforces an explicit allowlist of Fireworks open-weight model families and rejects closed-weight provider identifiers before any HTTP request is constructed.
- Voice input (`src/skydive_lite/asr.py`) runs exclusively via local `whisper.cpp` (`whisper-cli`) or the deterministic fixture stub — audio is never uploaded to a remote ASR service.

## Operational Recommendations

- Always test new tasks or workflows in default dry-run mode before passing `--live`.
- Scope live runs to specific target applications with `--allow-app`.
- Never commit `FIREWORKS_API_KEY`, `.env` files, or screenshots containing personal/production data.
- Grant macOS Screen Recording and Accessibility permissions only to the specific terminal or compiled `native/macos_bridge` binary you trust, and revoke them when not in use.

## Reporting a Vulnerability

If you discover a security vulnerability (such as a safety gate bypass, prompt-injection escape, `AXSecureTextField` redaction flaw, or `Esc-Esc` kill-switch failure):

1. **Do not open a public GitHub issue** with exploit details.
2. Report it privately using GitHub Security Advisories on [ameya-deshmukh/skydive-lite](https://github.com/ameya-deshmukh/skydive-lite/security/advisories/new).
3. Include a minimal reproduction (exact action/frame payload or FixtureApp scenario), affected version, and expected vs. observed safety verdict.

We aim to acknowledge security reports within **48 hours** and provide a remediation plan or patch as quickly as possible.
