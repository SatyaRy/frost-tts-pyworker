"""Vast.ai Serverless PyWorker entrypoint for Frost TTS (VoxCPM2-Khmer)."""

from vastai import (
    BenchmarkConfig,
    HandlerConfig,
    LogActionConfig,
    Worker,
    WorkerConfig,
)

MODEL_SERVER_URL = "http://127.0.0.1"
MODEL_SERVER_PORT = 8000
MODEL_LOG_FILE = "/workspace/serve.log"
MODEL_HEALTHCHECK_URL = "/health"

BENCHMARK_DATASET = [
    {
        "text": "សួស្តី ខ្ញុំគឺជាសំឡេង Frost ជាភាសាខ្មែរធម្មជាតិ។",
        "voice_preset": "frost",
        "cfg_value": 2.0,
        "inference_timesteps": 10,
    }
]

worker_config = WorkerConfig(
    model_server_url=MODEL_SERVER_URL,
    model_server_port=MODEL_SERVER_PORT,
    model_log_file=MODEL_LOG_FILE,
    model_healthcheck_url=MODEL_HEALTHCHECK_URL,
    handlers=[
        HandlerConfig(
            route="/v1/tts/synthesize-json",
            allow_parallel_requests=False,
            max_queue_time=60.0,
            workload_calculator=lambda payload: max(
                50.0, float(len(str(payload.get("text", ""))))
            ),
            benchmark_config=BenchmarkConfig(
                dataset=BENCHMARK_DATASET,
                runs=1,
                concurrency=1,
                do_warmup=False,
            ),
        ),
    ],
    log_action_config=LogActionConfig(
        on_load=["FROST_VOXCPM2_READY"],
        on_error=[
            "Traceback (most recent call last):",
            "CUDA out of memory",
            "RuntimeError:",
        ],
        on_info=["Loading VoxCPM2 model:", "Fetching"],
    ),
)

if __name__ == "__main__":
    Worker(worker_config).run()
