---
title: Ace-Step Studio
emoji: 🎵
colorFrom: gray
colorTo: gray
sdk: gradio
sdk_version: 6.12.0
app_file: app.py
pinned: false
license: mit
short_description: Minimalist dark UI for ACE-Step music generation
models:
  - ACE-Step/Ace-Step1.5
  - ACE-Step/acestep-v15-xl-turbo
preload_from_hub:
  - ACE-Step/Ace-Step1.5
  - ACE-Step/acestep-v15-xl-turbo
---

# ACE-Step Studio

A minimalist, dark-themed interface for generating music with [ACE-Step](https://github.com/ace-step/ACE-Step).

**Model**: `ACE-Step/acestep-v15-xl-turbo` — generates 1 minute of audio in ~2 seconds (8-step turbo distillation).

## Usage

1. Enter style tags (e.g. `lo-fi, chill, piano, female vocals`)
2. Write lyrics with `[verse]`, `[chorus]`, `[bridge]` section markers
3. Hit **Generate** — a waveform appears when ready
4. Use **✨ Inspire me** to auto-generate lyrics via LLM
