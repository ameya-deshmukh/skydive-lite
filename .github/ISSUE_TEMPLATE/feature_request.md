---
name: Feature request
about: Suggest an improvement to the agent loop, safety gate, native bridge, or benchmark suite
title: "[feat] "
labels: enhancement
assignees: ""
---

## Problem / Motivation
Describe the problem, bottleneck, or missing benchmark signal you want to address.

## Proposed Design
Describe the proposed behavior, CLI flags, protocol extension, or benchmark task.

## Core Invariant Alignment
Please check how this proposal interacts with `skydive-lite`'s core guarantees:
- **100% open-weights on Fireworks:** Does this keep all runtime model calls inside `assert_open_weights_model()`?
- **Dry-run by default & fail-closed safety:** Does this preserve `--dry-run` default, Tier-1/Tier-2 safety gates, `Esc-Esc` halt, and `AXSecureTextField` pixel blackout?
- **Honest benchmarks:** If benchmark-related, does it preserve full denominators (including timeouts, HTTP 429s, and malformed outputs) and raw JSONL reproducibility?

## Alternatives Considered
Any alternative approaches or tradeoffs you considered.
