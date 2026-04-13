import asyncio
import logging

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ROUTER_")

    gpu_instance_url: str = "http://204.12.163.236:8001"
    tpu_instance_url: str = "http://34.59.255.104:8002"
    host: str = "0.0.0.0"
    port: int = 8000


settings = Settings()

GPU_DIGITS = list(range(5))    # 0-4
TPU_DIGITS = list(range(5, 10))  # 5-9

app = FastAPI(title="Diffusion Model Router")
_logger = logging.getLogger(__name__)


class TrainRequest(BaseModel):
    epochs: int | None = None
    batch_size: int | None = None


class GenerateRequest(BaseModel):
    digit: int


@app.post("/train", status_code=202)
async def train(request: TrainRequest = TrainRequest()):
    gpu_payload: dict = {"digits": GPU_DIGITS}
    tpu_payload: dict = {"digits": TPU_DIGITS}
    if request.epochs is not None:
        gpu_payload["epochs"] = request.epochs
        tpu_payload["epochs"] = request.epochs
    if request.batch_size is not None:
        gpu_payload["batch_size"] = request.batch_size
        tpu_payload["batch_size"] = request.batch_size

    _logger.info("dispatching train to both instances", extra={"gpu_digits": GPU_DIGITS, "tpu_digits": TPU_DIGITS})

    async with httpx.AsyncClient(timeout=None) as client:
        gpu_result, tpu_result = await asyncio.gather(
            client.post(f"{settings.gpu_instance_url}/train", json=gpu_payload),
            client.post(f"{settings.tpu_instance_url}/train", json=tpu_payload),
            return_exceptions=True,
        )

    def _unwrap(result: httpx.Response | BaseException) -> dict:
        if isinstance(result, BaseException):
            return {"error": str(result)}
        return result.json()

    return {
        "gpu_instance": _unwrap(gpu_result),
        "tpu_instance": _unwrap(tpu_result),
    }


@app.post("/generate")
async def generate(request: GenerateRequest):
    if not (0 <= request.digit <= 9):
        raise HTTPException(status_code=400, detail="digit must be between 0 and 9")

    if request.digit in GPU_DIGITS:
        target_url = f"{settings.gpu_instance_url}/generate"
        instance = "gpu"
    else:
        target_url = f"{settings.tpu_instance_url}/generate"
        instance = "tpu"

    _logger.info("routing generate request", extra={"digit": request.digit, "instance": instance})

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(target_url, json={"digit": request.digit})

    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=resp.text)

    return resp.json()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host=settings.host, port=settings.port)
