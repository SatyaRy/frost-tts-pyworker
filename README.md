# Frost TTS GPU Worker (`frost-tts-pyworker`)

FastAPI GPU inference worker for **Frost TTS** running [`ravuthz/VoxCPM2-khmer`](https://huggingface.co/ravuthz/VoxCPM2-khmer) (fine-tuned from [`openbmb/VoxCPM2`](https://huggingface.co/openbmb/VoxCPM2)) at **48 kHz studio mono WAV** on on-demand Vast.ai GPUs (with automatic 2-replica concurrency on 24 GB GPUs like RTX 3090/4090 and NVMe fast-resume via [`onstart_ondemand.sh`](./onstart_ondemand.sh)).

## Built-In Studio Voice Anchors (`voices/`)

All reference WAVs are mastered at **48 kHz mono `pcm_s16le`** with clean Unicode NFC Khmer `.txt` transcripts (`។`-terminated to prevent prompt-to-target syllable fusion):

| Preset Slug | Reference Files | Mode | Character / Vocal Profile |
|---|---|---|---|
| `frost` *(default)* | `frost_mentor.wav` / `.txt` | Ultimate Cloning | Deep, wise male narrator |
| `rcb` | `rcb_ref.wav` / `.txt` | RCB Mood LoRA (`r=64, alpha=128`) | Smooth conversational male actor |
| `bopha` | `bopha.wav` / `.txt` | Ultimate Cloning (+ `mood` override) | Young female lead / princess (bright, graceful) |
| `neary` | `neary.wav` / `.txt` | Ultimate Cloning (+ `mood` override) | Mature expressive female / mother (warm, lively) |
| `dara` | `dara.wav` / `.txt` | Ultimate Cloning (+ `mood` override) | Young male hero (earnest, energetic) |
| `vireak` | `vireak.wav` / `.txt` | Ultimate Cloning (+ `mood` override) | Calm young-adult male companion (smooth, grounded) |
| `reach` | `reach.wav` / `.txt` | Ultimate Cloning (+ `mood` override) | Regal mature male king / leader (deep, commanding) |
| `kroeun` | `kroeun.wav` / `.txt` | Ultimate Cloning (+ `mood` override) | Wise elder / grandfather (warm, gravelly mentor) |
| `mean` | `mean.wav` / `.txt` | Ultimate Cloning (+ `mood` override) | Sly antagonist / villain (sharp, smug, menacing) |
| `yakkha` | `yakkha.wav` / `.txt` | Ultimate Cloning (+ `mood` override) | Heavy bass guardian / boss (ultra-deep, booming) |
| `soth` | `soth.wav` / `.txt` | Ultimate Cloning (+ `mood` override) | Jovial gruff captain (hearty, upbeat) |

## Synthesis Modes (`serve_voxcpm2.py`)
- **Ultimate Voice Cloning** (default for `frost` and all 9 animation actors when `mood` is omitted): passes `reference_wav_path`, `prompt_wav_path`, and NFC-normalized `prompt_text` for exact timbre and natural acting match.
- **Controllable Mood Cloning** (automatic for `rcb` or when `mood` is passed on any actor): passes `reference_wav_path` + `(<style>)<text>` so emotional acting overrides (`happy`, `angry`, `sad`, `excited`, `scared`, `whisper`, `sarcastic`, `serious`, `playful`, etc.) steer delivery while keeping vocal identity.

## Endpoints
- `GET /health` — Readiness, loaded `model_id`, replica count, `rcb_lora_loaded`, and `available_presets`
- `POST /v1/tts/synthesize` — Direct binary `audio/wav` response with `X-Actor`, `X-Sample-Rate`, `X-Duration-Ms`, `X-Lora-Enabled` headers
- `POST /v1/tts/synthesize-json` — JSON response with base64 WAV (Vast.ai Serverless PyWorker compatible)

## Bootstrapping on Vast.ai
- **Khmer TTS (port `8000`)**: [`onstart_ondemand.sh`](./onstart_ondemand.sh) syncs this repo via `git pull --ff-only`, caches `ravuthz/VoxCPM2-khmer` + RCB Mood LoRA onto persistent NVMe storage once, and launches `serve_voxcpm2.py` on port `8000` for ~35–46s fast-resume restarts.
- **Blender 5.3.1 GPU Render (port `8100`)**: [`onstart_blender.sh`](./onstart_blender.sh) + [`Dockerfile.blender`](./Dockerfile.blender) launches `serve_blender.py` on port `8100`.
- **Unity 6 GPU Compile, Lightmap Bake & 3D Render (port `8200`)**: [`onstart_unity.sh`](./onstart_unity.sh) + [`Dockerfile.unity`](./Dockerfile.unity) installs Unity CLI + Unity 6 Editor onto persistent NVMe (`/workspace/unity_editors`), preserves per-project `Library/` caches under `/workspace/unity_projects/<slug>`, starts headless `Xvfb :99` with NVIDIA Vulkan/GLX + NVENC, and launches [`serve_unity.py`](./serve_unity.py) with [`unity_worker_hook.cs`](./unity_worker_hook.cs) on port `8200`.
