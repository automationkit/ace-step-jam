import os
import sys
import base64
import tempfile
import traceback
import numpy as np
import soundfile as sf

# ── CRITICAL: import spaces BEFORE torch and acestep ─────────────────────────
# spaces monkey-patches CUDA init hooks so ZeroGPU can intercept GPU allocation.
try:
    import spaces
    HAS_SPACES = True
except ImportError:
    HAS_SPACES = False

# Clear proxies that may interfere
for _v in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"]:
    os.environ.pop(_v, None)
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

# Fix PermissionError on ZeroGPU: /home/user/.cache is not writable.
# Redirect HF module cache + matplotlib config to /tmp.
os.environ.setdefault("HF_MODULES_CACHE", "/tmp/hf_modules")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

# Add bundled nano-vllm to path (needed by LLM handler; do this before any acestep import)
_current_dir = os.path.dirname(os.path.abspath(__file__))
_nano_vllm = os.path.join(_current_dir, "acestep", "third_parts", "nano-vllm")
if os.path.exists(_nano_vllm):
    sys.path.insert(0, _nano_vllm)

import torch
from acestep.handler import AceStepHandler
from gradio import Server
from fastapi.responses import HTMLResponse
from openai import OpenAI

# ── Model Loading ─────────────────────────────────────────────────────────────
# AceStepHandler downloads both ACE-Step/Ace-Step1.5 (VAE + text encoder)
# and ACE-Step/acestep-v15-xl-turbo (transformer) into persistent_storage_path.
# preload_from_hub in README pre-downloads them at build time so startup is fast.

def _get_storage_path():
    if os.path.exists("/data"):
        try:
            t = "/data/.write_test"
            with open(t, "w") as f:
                f.write("x")
            os.remove(t)
            return "/data"
        except OSError:
            pass
    p = os.path.join(_current_dir, "data")
    os.makedirs(p, exist_ok=True)
    return p

_storage = _get_storage_path()
print(f"[startup] Storage: {_storage}")

handler = AceStepHandler(persistent_storage_path=_storage)
_status, _ready = handler.initialize_service(
    project_root=_current_dir,
    config_path="acestep-v15-xl-turbo",
    device="auto",
    use_flash_attention=handler.is_flash_attention_available(),
    compile_model=False,
    offload_to_cpu=False,
    offload_dit_to_cpu=False,
)
print(f"[startup] Handler: ready={_ready} — {_status}")

# ── GPU Inference Function ────────────────────────────────────────────────────
# RULE: @spaces.GPU and @app.api MUST be on SEPARATE functions. Never stack.

if HAS_SPACES:
    @spaces.GPU(duration=120)
    def _generate_gpu(prompt, lyrics, audio_duration, infer_steps, seed):
        return _run_inference(prompt, lyrics, audio_duration, infer_steps, seed)
else:
    def _generate_gpu(prompt, lyrics, audio_duration, infer_steps, seed):
        return _run_inference(prompt, lyrics, audio_duration, infer_steps, seed)


def _run_inference(prompt, lyrics, audio_duration, infer_steps, seed) -> str:
    """Core inference using v1.5 AceStepHandler. Returns path to saved WAV."""
    use_random = seed < 0
    result = handler.generate_music(
        captions=prompt,
        lyrics=lyrics,
        audio_duration=audio_duration,
        inference_steps=infer_steps,
        guidance_scale=7.0,
        use_random_seed=use_random,
        seed=None if use_random else seed,
        infer_method="ode",
        shift=1.0,
        use_adg=False,
        vocal_language="en",
    )

    if not result.get("success"):
        raise RuntimeError(result.get("error", "generation failed"))

    audio_dict = result["audios"][0]
    tensor = audio_dict["tensor"]   # [channels, samples], CPU float32
    sr = audio_dict["sample_rate"]

    # Convert to numpy [samples, channels] or [samples] for soundfile
    data = tensor.cpu().float().numpy()
    if data.ndim == 2:
        data = data.T                          # → [samples, channels]
        if data.shape[1] == 1:
            data = data[:, 0]                  # collapse mono

    # Peak-normalize as safety net (v1.5 DCAE should already be scaled correctly)
    peak = np.abs(data).max()
    if peak > 1e-4:
        data = (data / peak * 0.95).astype(np.float32)

    out_path = os.path.join(tempfile.mkdtemp(), "output.wav")
    sf.write(out_path, data, sr)
    return out_path


# ── gr.Server App ─────────────────────────────────────────────────────────────
app = Server(title="ACE-Step Studio")


# ── API: Generate music ───────────────────────────────────────────────────────
@app.api(name="generate", concurrency_limit=1, time_limit=180)
def generate(
    prompt: str,
    lyrics: str,
    audio_duration: float = 60.0,
    infer_step: int = 8,
    seed: int = -1,
) -> str:
    """Generate music from style tags and lyrics. Returns a base64 WAV data URL."""
    try:
        wav_path = _generate_gpu(prompt, lyrics, audio_duration, infer_step, seed)
        with open(wav_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
        return f"data:audio/wav;base64,{encoded}"
    except Exception as e:
        print(f"[generate ERROR] {type(e).__name__}: {e}")
        print(traceback.format_exc())
        raise


# ── API: LLM lyrics inspiration ───────────────────────────────────────────────
@app.api(name="inspire", concurrency_limit=4)
def inspire(genre_hint: str = "") -> str:
    """Generate lyrics via HF Inference Router. Token is server-side only."""
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        return "[Error: HF_TOKEN not configured in Space secrets]"

    client = OpenAI(base_url="https://router.huggingface.co/v1", api_key=token)
    genre = genre_hint.strip() or "original"
    try:
        import re
        resp = client.chat.completions.create(
            model="Qwen/Qwen3-8B",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a lyricist. Write song lyrics using "
                        "[verse], [chorus], and optionally [bridge] markers. "
                        "Return ONLY the lyrics."
                    ),
                },
                {"role": "user", "content": f"Write lyrics for a {genre} song. /no_think"},
            ],
            max_tokens=600,
            temperature=0.9,
        )
        content = resp.choices[0].message.content
        return re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    except Exception as e:
        return f"[Error: {e}]"


# ── Serve custom HTML frontend ────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def homepage():
    with open("index.html", "r") as f:
        return f.read()


# Required by HF Spaces runtime
demo = app

if __name__ == "__main__":
    demo.launch(show_error=True, ssr_mode=False)
