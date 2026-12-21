"""Generate local serving commands; this module does not launch or submit jobs."""
from dataclasses import dataclass


@dataclass
class ServerSpec:
    backend: str
    model_path: str
    port: int = 8000
    tensor_parallel: int = 1
    pipeline_parallel: int = 1
    max_model_len: int = 32768
    max_running_requests: int = 128
    max_batched_tokens: int = 16384
    gpu_memory_fraction: float = 0.85
    qwen35_triton: bool = True
    gpu_ids: str | None = None

    def command(self) -> tuple[list[str], dict[str, str]]:
        if min(self.tensor_parallel, self.pipeline_parallel, self.max_model_len,
               self.max_running_requests, self.max_batched_tokens) <= 0:
            raise ValueError('serving limits must be positive')
        if not 0 < self.gpu_memory_fraction < 1:
            raise ValueError('gpu_memory_fraction must be in (0,1)')
        if self.gpu_ids and len(self.gpu_ids.split(',')) < self.tensor_parallel * self.pipeline_parallel:
            raise ValueError('not enough visible GPUs for the requested TP/PP topology')
        visible = {'CUDA_VISIBLE_DEVICES': self.gpu_ids} if self.gpu_ids else {}
        if self.backend == "vllm":
            cmd = ["vllm", "serve", self.model_path, "--host", "127.0.0.1", "--port", str(self.port),
                   "--tensor-parallel-size", str(self.tensor_parallel),
                   "--pipeline-parallel-size", str(self.pipeline_parallel),
                   "--max-model-len", str(self.max_model_len),
                   "--max-num-seqs", str(self.max_running_requests),
                   "--max-num-batched-tokens", str(self.max_batched_tokens),
                   "--gpu-memory-utilization", str(self.gpu_memory_fraction), "--enable-prefix-caching"]
            env = {"MAX_JOBS": "4", **visible}
            if self.qwen35_triton:
                cmd += ["--gdn-prefill-backend", "triton"]
                env["VLLM_GDN_PREFILL_BACKEND"] = "triton"
            return cmd, env
        if self.backend == "sglang":
            if self.pipeline_parallel != 1:
                raise ValueError("SGLang PP flags are version dependent; configure separately")
            return ["python", "-m", "sglang.launch_server", "--model-path", self.model_path,
                    "--host", "127.0.0.1", "--port", str(self.port),
                    "--tp-size", str(self.tensor_parallel),
                    "--context-length", str(self.max_model_len),
                    "--mem-fraction-static", str(self.gpu_memory_fraction),
                    "--max-running-requests", str(self.max_running_requests)], {"MAX_JOBS": "4", **visible}
        raise ValueError(f"unsupported serving backend {self.backend}")
