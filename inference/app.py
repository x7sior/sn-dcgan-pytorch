import io

import torch
import torchvision.utils as vutils
from fastapi import FastAPI, Query, Response

from inference.generate import create_generator, device

app = FastAPI(title="SN-DCGAN")
G = create_generator()  # один раз при старте, а не на каждый запрос


@app.get("/health")
def health():
    return {"status": "ok", "device": str(device)}


@app.get("/generate")
def generate(n: int = Query(1, ge=1, le=16), seed: int | None = None):
    rng = torch.Generator()
    if seed is None:
        rng.seed()
    else:
        rng.manual_seed(seed)

    noise = torch.randn(n, G.nz, 1, 1, generator=rng).to(device)
    with torch.inference_mode():
        images = G(noise).cpu()

    buf = io.BytesIO()
    vutils.save_image(images, buf, format="png", nrow=4, normalize=True, value_range=(-1, 1))
    return Response(buf.getvalue(), media_type="image/png")
