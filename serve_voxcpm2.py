#!/usr/bin/env python3
"""FastAPI GPU inference server for VoxCPM2 Khmer TTS (48 kHz studio output).

Supports native Khmer storytelling and multi-actor animation voices:
  - frost  -> Deep, wise narrator (Ultimate Cloning, default)
  - rcb    -> Smooth conversational actor (RCB Mood LoRA Controllable Cloning)
  - bopha  -> Young female lead / princess (bright, graceful, clear)
  - neary  -> Mature expressive female / mother (warm, lively)
  - dara   -> Young male hero (earnest, energetic)
  - vireak -> Calm male companion (smooth, grounded young-adult male)
  - reach  -> Regal mature male / king (deep, commanding, dignified)
  - kroeun -> Wise elder / grandfather (warm, gravelly mentor)
  - mean   -> Sly antagonist / advisor (sharp, smug, menacing)
  - yakkha -> Heavy bass guardian / boss (booming, ominous deep voice)
  - soth   -> Jovial gruff captain (upbeat, friendly rough-edged male)

Supports both direct HTTP (`POST /v1/tts/synthesize` -> audio/wav) and
Vast.ai Serverless PyWorker (`POST /v1/tts/synthesize-json` -> JSON with base64 WAV).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import re
import tempfile
import unicodedata
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import soundfile as sf
import torch
from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field
from voxcpm import VoxCPM
from voxcpm.model.voxcpm import LoRAConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("frost.voxcpm2")

SCRIPT_DIR = Path(__file__).resolve().parent
LOCAL_MODEL_DIR = Path(os.getenv("VOXCPM_LOCAL_MODEL_DIR", "/workspace/models/VoxCPM2-khmer"))
MODEL_ID = (
    str(LOCAL_MODEL_DIR)
    if (LOCAL_MODEL_DIR / "model.safetensors").is_file()
    else os.getenv("VOXCPM_MODEL_ID", "ravuthz/VoxCPM2-khmer")
)
OPTIMIZE_MODEL = os.getenv("VOXCPM_OPTIMIZE", "false").strip().lower() == "true"
VOICES_DIR = Path(os.getenv("VOXCPM_VOICES_DIR", str(SCRIPT_DIR / "voices")))
DEFAULT_VOICE_PRESET = os.getenv("VOXCPM_DEFAULT_VOICE_PRESET", "frost")
DEFAULT_RCB_LORA_DIR = SCRIPT_DIR / "lora" / "rcb"
_RAW_LORA_PATH = os.getenv("VOXCPM_RCB_LORA_PATH") or os.getenv("VOXCPM_LORA_PATH") or str(DEFAULT_RCB_LORA_DIR)
RCB_LORA_PATH = (
    _RAW_LORA_PATH
    if _RAW_LORA_PATH and (Path(_RAW_LORA_PATH) / "lora_config.json").is_file()
    else None
)
DEFAULT_REF_AUDIO = os.getenv("VOXCPM_DEFAULT_REF_AUDIO") or None
DEFAULT_REF_TEXT_FILE = os.getenv("VOXCPM_DEFAULT_REF_TEXT_FILE") or None
DEFAULT_REF_TEXT = os.getenv("VOXCPM_DEFAULT_REF_TEXT") or None
if not DEFAULT_REF_TEXT and DEFAULT_REF_TEXT_FILE and Path(DEFAULT_REF_TEXT_FILE).exists():
    DEFAULT_REF_TEXT = Path(DEFAULT_REF_TEXT_FILE).read_text(encoding="utf-8").strip()
API_KEY = os.getenv("TTS_PROVIDER_API_KEY", "")

VOICE_PRESET_MAP: dict[str, tuple[str, str, bool]] = {
    # slug: (wav_filename, txt_filename, uses_rcb_lora)
    # Core narrator & conversational actors
    "frost": ("frost_mentor.wav", "frost_mentor.txt", False),
    "rcb": ("rcb_ref.wav", "rcb_ref.txt", True),
    # Animation dialogue cast (Ultimate Cloning by default; Controllable Mood Cloning when `mood` is passed)
    "bopha": ("bopha.wav", "bopha.txt", False),
    "neary": ("neary.wav", "neary.txt", False),
    "dara": ("dara.wav", "dara.txt", False),
    "vireak": ("vireak.wav", "vireak.txt", False),
    "reach": ("reach.wav", "reach.txt", False),
    "kroeun": ("kroeun.wav", "kroeun.txt", False),
    "mean": ("mean.wav", "mean.txt", False),
    "yakkha": ("yakkha.wav", "yakkha.txt", False),
    "soth": ("soth.wav", "soth.txt", False),
}

MOOD_STYLE_PRESETS: dict[str, str] = {
    "neutral": "warm, natural conversational tone, clear smooth delivery",
    "conversational": "warm, natural conversational tone, clear smooth delivery",
    "calm": "calm, warm, smooth relaxed storytelling voice, steady pace",
    "warm": "warm, friendly, natural conversational tone, clear smooth delivery",
    "playful": "playful, lively, cheerful teasing tone, expressive dynamic pitch",
    "cheerful": "cheerful, upbeat, friendly expressive tone, animated pitch",
    "happy": "happy, upbeat, cheerful enthusiastic tone, lively delivery",
    "excited": "excited, enthusiastic, upbeat energetic triumphant tone, animated pitch, fast energetic pace",
    "intense": "intense, firm, emphatic loud voice, strong projection, dynamic expression",
    "angry": "angry, intense, firm loud voice, strong emphatic projection, frustrated",
    "sad": "sad, soft, gentle, slow measured pace, melancholic low volume, heartfelt",
    "scared": "scared, panicked, urgent startled voice, fast tense pace, high pitch",
    "whisper": "whispering, quiet secretive tone, nervous, close microphone, soft breathy voice",
    "serious": "serious, confident, deep steady voice, firm authoritative delivery",
    "sarcastic": "sarcastic, playful teasing tone, dry expressive pitch swings",
}


_KHMER_SCRIPT_RE = re.compile(r"[\u1780-\u17FF]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_SPACE_BEFORE_KHMER_PUNCT_RE = re.compile(r"\s+([។៕៖])")
_SENTENCE_END_CHARS = ("។", "៕", ".", "!", "?", "。", "！", "？")


def _normalize_text(text: str) -> str:
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\n", " ")
    cleaned = _SPACE_BEFORE_KHMER_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def _format_prompt_text(prompt_text: str | None) -> str | None:
    """Normalize prompt_text for VoxCPM2 continuation (`prompt_text + target_text`).

    VoxCPM2 concatenates `prompt_text` and `target_text` directly with no separator.
    Guaranteeing NFC Unicode, terminal punctuation (`។` for Khmer), and a single
    trailing space prevents prompt-to-target syllable fusion and continuation bleed.
    """
    if not prompt_text:
        return None
    cleaned = _normalize_text(prompt_text)
    if not cleaned:
        return None
    if not cleaned.endswith(_SENTENCE_END_CHARS):
        cleaned += "។" if _KHMER_SCRIPT_RE.search(cleaned) else "."
    return f"{cleaned} "


def _resolve_style_prompt(style_prompt: str | None, mood: str | None) -> str | None:
    if style_prompt and style_prompt.strip():
        key = style_prompt.strip().lower().replace(" ", "_").replace("-", "_")
        return MOOD_STYLE_PRESETS.get(key, style_prompt.strip())
    if mood and mood.strip():
        key = mood.strip().lower().replace(" ", "_").replace("-", "_")
        return MOOD_STYLE_PRESETS.get(key, mood.strip())
    return None


def _load_lora_config(lora_dir: str) -> LoRAConfig:
    cfg_path = Path(lora_dir) / "lora_config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    lc_dict = raw.get("lora_config", raw) if isinstance(raw, dict) else {}
    return LoRAConfig(**lc_dict)

state: dict[str, object] = {}


def _detect_replica_count() -> int:
    override = os.getenv("VOXCPM_REPLICAS", "").strip()
    if override.isdigit() and int(override) >= 1:
        return int(override)
    if not torch.cuda.is_available():
        return 1
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    # Each VoxCPM2 replica uses ~7.5-8.5 GB VRAM; 2 replicas fit safely in 24 GB (RTX 3090/4090)
    # and double batch throughput with zero voice quality regression!
    return 2 if vram_gb >= 21.0 else 1


def resolve_preset(preset_slug: str | None) -> tuple[str | None, str | None, str, bool]:
    slug = (preset_slug or DEFAULT_VOICE_PRESET).strip().lower()
    mapping = VOICE_PRESET_MAP.get(slug)
    if mapping:
        wav_name, txt_name, uses_lora = mapping
        wav_path = VOICES_DIR / wav_name
        txt_path = VOICES_DIR / txt_name
        wav_str = str(wav_path) if wav_path.exists() else None
        txt_str = txt_path.read_text(encoding="utf-8").strip() if txt_path.exists() else None
        return wav_str, txt_str, slug, uses_lora

    if DEFAULT_REF_AUDIO and Path(DEFAULT_REF_AUDIO).exists():
        return DEFAULT_REF_AUDIO, DEFAULT_REF_TEXT, slug, False

    fallback_wav = VOICES_DIR / "frost_mentor.wav"
    fallback_txt = VOICES_DIR / "frost_mentor.txt"
    if fallback_wav.exists():
        txt = fallback_txt.read_text(encoding="utf-8").strip() if fallback_txt.exists() else None
        return str(fallback_wav), txt, "frost", False

    return DEFAULT_REF_AUDIO, DEFAULT_REF_TEXT, slug, False


def _set_lora_enabled(model: VoxCPM, enabled: bool) -> bool:
    tts_model = getattr(model, "tts_model", None)
    if tts_model is not None and hasattr(tts_model, "set_lora_enabled"):
        tts_model.set_lora_enabled(enabled)
        return enabled
    return False


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    kwargs: dict[str, object] = {
        "load_denoiser": False,
        "optimize": OPTIMIZE_MODEL,
    }
    has_rcb_lora = False
    if RCB_LORA_PATH and (Path(RCB_LORA_PATH) / "lora_config.json").is_file():
        kwargs["lora_config"] = _load_lora_config(RCB_LORA_PATH)
        kwargs["lora_weights_path"] = RCB_LORA_PATH
        has_rcb_lora = True
        logger.info("Loading VoxCPM2 model %s with RCB Mood LoRA at %s (optimize=%s)", MODEL_ID, RCB_LORA_PATH, OPTIMIZE_MODEL)
    else:
        logger.info("Loading base VoxCPM2 model: %s (optimize=%s, no RCB LoRA)", MODEL_ID, OPTIMIZE_MODEL)

    replicas_count = _detect_replica_count()
    logger.info(
        "Loading %d VoxCPM2 replica(s) from %s (optimize=%s, has_rcb_lora=%s)",
        replicas_count,
        MODEL_ID,
        OPTIMIZE_MODEL,
        has_rcb_lora,
    )

    pool: asyncio.Queue[tuple[int, VoxCPM, torch.cuda.Stream | None]] = asyncio.Queue()
    first_model: VoxCPM | None = None
    for idx in range(replicas_count):
        m = VoxCPM.from_pretrained(MODEL_ID, **kwargs)
        if has_rcb_lora:
            _set_lora_enabled(m, False)
        stream = torch.cuda.Stream() if torch.cuda.is_available() else None
        if first_model is None:
            first_model = m
        await pool.put((idx, m, stream))

    assert first_model is not None
    state["model"] = first_model
    state["pool"] = pool
    state["replicas"] = replicas_count
    state["has_rcb_lora"] = has_rcb_lora
    state["sample_rate"] = int(getattr(first_model.tts_model, "sample_rate", 48000))
    state["device"] = "cuda" if torch.cuda.is_available() else "cpu"

    available_presets = [
        slug
        for slug, (wav_name, _, uses_lora) in VOICE_PRESET_MAP.items()
        if (VOICES_DIR / wav_name).exists() or (uses_lora and has_rcb_lora)
    ]
    state["available_presets"] = available_presets
    logger.info(
        "FROST_VOXCPM2_READY model=%s device=%s replicas=%d sample_rate=%s has_rcb_lora=%s presets=%s",
        MODEL_ID,
        state["device"],
        replicas_count,
        state["sample_rate"],
        has_rcb_lora,
        ",".join(available_presets),
    )
    yield
    state.clear()


app = FastAPI(title="Frost TTS VoxCPM2-Khmer Multi-Actor Worker", lifespan=lifespan)


class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    voice_preset: str | None = None
    model_id: str | None = None
    mood: str | None = None
    style_prompt: str | None = None
    reference_audio_url: str | None = None
    reference_text: str | None = None
    lora_path: str | None = None
    cfg_value: float = Field(default=2.0, ge=0.5, le=10.0)
    inference_timesteps: int = Field(default=10, ge=1, le=50)


@app.get("/health")
async def health():
    return {
        "status": "ok" if "pool" in state else "loading",
        "model_id": MODEL_ID,
        "replicas": int(state.get("replicas", 0)),
        "rcb_lora_loaded": bool(state.get("has_rcb_lora", False)),
        "default_voice": DEFAULT_VOICE_PRESET,
        "available_presets": state.get("available_presets", []),
        "device": state.get("device", "unknown"),
        "sample_rate": state.get("sample_rate", 48000),
    }


async def _run_synthesis(payload: SynthesizeRequest) -> tuple[bytes, int, int, str, bool]:
    pool = state.get("pool")
    if pool is None:
        raise HTTPException(status_code=503, detail="Model is still loading")

    preset_wav, preset_txt, resolved_preset, want_rcb_lora = resolve_preset(payload.voice_preset)
    has_rcb_lora = bool(state.get("has_rcb_lora", False))
    enable_lora = bool(want_rcb_lora and has_rcb_lora)

    ref_wav_path: str | None = None
    prompt_text: str | None = payload.reference_text
    temp_file: Path | None = None

    ref_source = payload.reference_audio_url or preset_wav
    if not payload.reference_audio_url:
        prompt_text = preset_txt or payload.reference_text

    try:
        if ref_source:
            if ref_source.startswith(("http://", "https://")):
                async with httpx.AsyncClient(timeout=20.0) as client:
                    resp = await client.get(ref_source)
                    resp.raise_for_status()
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    tf.write(resp.content)
                    ref_wav_path = tf.name
                    temp_file = Path(tf.name)
            else:
                local_ref = Path(ref_source)
                if not local_ref.exists():
                    raise HTTPException(
                        status_code=400,
                        detail=f"Reference audio file not found on worker: {ref_source}",
                    )
                ref_wav_path = str(local_ref)

        resolved_style = _resolve_style_prompt(payload.style_prompt, payload.mood)
        clean_target_text = _normalize_text(payload.text)
        formatted_prompt_text = _format_prompt_text(prompt_text)

        # For mood-trained LoRA actors (rcb) or explicit mood overrides, use Controllable Voice Cloning
        # (reference_wav_path ONLY + parenthetical style prompt) so emotion/acting is never overridden
        # by flat audio continuation. Keep Ultimate Cloning for default narrator (frost).
        use_controllable_mood = bool(enable_lora or payload.mood)
        use_ultimate_cloning = bool(
            ref_wav_path and formatted_prompt_text and not use_controllable_mood
        )

        effective_style = resolved_style or (
            MOOD_STYLE_PRESETS["neutral"] if enable_lora else None
        )
        text_input = (
            f"({effective_style}){clean_target_text}"
            if effective_style and not use_ultimate_cloning
            else clean_target_text
        )

        generate_kwargs: dict[str, object] = {
            "text": text_input,
            "cfg_value": payload.cfg_value,
            "inference_timesteps": payload.inference_timesteps,
        }
        if use_ultimate_cloning:
            generate_kwargs["reference_wav_path"] = ref_wav_path
            generate_kwargs["prompt_wav_path"] = ref_wav_path
            generate_kwargs["prompt_text"] = formatted_prompt_text
        elif ref_wav_path:
            generate_kwargs["reference_wav_path"] = ref_wav_path

        # Lease an isolated model replica + CUDA stream from the pool so 2 lines
        # synthesize concurrently on 24 GB GPUs with zero actor cross-bleed.
        replica_id, model, cuda_stream = await pool.get()
        try:
            def _infer_sync():
                if has_rcb_lora:
                    _set_lora_enabled(model, enable_lora)
                with torch.inference_mode():
                    if cuda_stream is not None:
                        with torch.cuda.stream(cuda_stream):
                            out = model.generate(**generate_kwargs)
                        cuda_stream.synchronize()
                        return out
                    return model.generate(**generate_kwargs)

            logger.info(
                "Synthesizing replica=%d actor=%s lora_enabled=%s ultimate_clone=%s chars=%d",
                replica_id,
                resolved_preset,
                enable_lora,
                use_ultimate_cloning,
                len(payload.text),
            )
            wav = await asyncio.to_thread(_infer_sync)
        finally:
            await pool.put((replica_id, model, cuda_stream))

        sample_rate = int(state.get("sample_rate", 48000))
        duration_ms = int((len(wav) / sample_rate) * 1000)

        buffer = io.BytesIO()
        sf.write(buffer, wav, sample_rate, format="WAV", subtype="PCM_16")
        return buffer.getvalue(), sample_rate, duration_ms, resolved_preset, enable_lora
    finally:
        if temp_file and temp_file.exists():
            temp_file.unlink(missing_ok=True)


def _check_auth(authorization: str | None) -> None:
    if API_KEY:
        expected = f"Bearer {API_KEY}"
        if authorization != expected:
            raise HTTPException(status_code=401, detail="Invalid API key")


@app.post("/v1/tts/synthesize")
async def synthesize(
    payload: SynthesizeRequest,
    authorization: str | None = Header(default=None),
):
    _check_auth(authorization)
    wav_bytes, sample_rate, duration_ms, resolved_preset, lora_enabled = await _run_synthesis(payload)
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Sample-Rate": str(sample_rate),
            "X-Duration-Ms": str(duration_ms),
            "X-Actor": resolved_preset,
            "X-Voice-Preset": resolved_preset,
            "X-Lora-Enabled": str(lora_enabled).lower(),
        },
    )


@app.post("/v1/tts/synthesize-json")
async def synthesize_json(
    payload: SynthesizeRequest,
    authorization: str | None = Header(default=None),
):
    _check_auth(authorization)
    wav_bytes, sample_rate, duration_ms, resolved_preset, lora_enabled = await _run_synthesis(payload)
    return {
        "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
        "content_type": "audio/wav",
        "sample_rate": sample_rate,
        "duration_ms": duration_ms,
        "actor": resolved_preset,
        "voice_preset": resolved_preset,
        "lora_enabled": lora_enabled,
        "model_id": MODEL_ID,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
    )
