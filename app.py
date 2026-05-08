"""
Visual Learning 3D Reconstruction — Backend (FIXED)
FastAPI server that proxies Tripo3D API calls with improved error handling.
"""

import io
import os
import uuid
import httpx
import asyncio
import logging
import time
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════
#  SET YOUR TRIPO KEY HERE
#  Get it from: https://platform.tripo3d.ai → API Keys
# ══════════════════════════════════════════════════
TRIPO_API_KEY = os.environ.get("TRIPO_API_KEY", "tsk_YLy1NHuuDZE82CpOJqK62S9rpt4DzaJPQNttzXYpgw8")
TRIPO_BASE    = "https://api.tripo3d.ai/v2/openapi"

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

triposr_model = None
DEVICE = "cpu"

@asynccontextmanager
async def lifespan(app: FastAPI):
    global triposr_model, DEVICE
    try:
        import torch
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        from tsr.system import TSR
        triposr_model = TSR.from_pretrained(
            "stabilityai/TripoSR",
            config_name="config.yaml",
            weight_name="model.ckpt",
        )
        triposr_model.renderer.set_chunk_size(131072)
        triposr_model.to(DEVICE)
        logger.info(f"TripoSR loaded on {DEVICE}")
    except Exception as e:
        logger.info(f"TripoSR not available — using Tripo cloud API: {e}")
    yield

app = FastAPI(title="Visual 3D Learning API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Serve the HTML file
@app.get("/")
async def serve_root():
    import pathlib
    for name in ["index_working__4_.html", "index_working__3_.html", "index_working.html", "index.html"]:
        if pathlib.Path(name).exists():
            return FileResponse(name, media_type="text/html")
    raise HTTPException(404, "Frontend HTML file not found. Place index_working__4_.html alongside app.py")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "triposr_loaded": triposr_model is not None,
        "tripo_api_ready": True,
        "device": DEVICE,
    }


# ── STEP 1: Upload image to Tripo ─────────────────
@app.post("/tripo/upload")
async def tripo_upload(file: UploadFile = File(...)):
    contents = await file.read()
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(
                f"{TRIPO_BASE}/upload",
                headers={"Authorization": f"Bearer {TRIPO_API_KEY}"},
                files={"file": (file.filename or "image.jpg", contents, file.content_type or "image/jpeg")},
            )
        if r.status_code != 200:
            raise HTTPException(r.status_code, f"Tripo upload failed: {r.text}")
        data = r.json()
        if data.get("code", -1) != 0:
            raise HTTPException(400, data.get("message", "Upload error"))
        return {"file_token": data["data"]["image_token"]}
    except httpx.TimeoutException:
        raise HTTPException(408, "Upload timeout: Tripo server took too long")
    except Exception as e:
        raise HTTPException(500, f"Upload error: {str(e)}")


# ── STEP 2: Create image-to-3D task ───────────────
@app.post("/tripo/generate")
async def tripo_generate(request: Request):
    body = await request.json()
    file_token = body.get("file_token")
    if not file_token:
        raise HTTPException(400, "file_token required")
    
    payload = {
        "type":            "image_to_model",
        "file":            {"type": "jpg", "file_token": file_token},
        "model_version":   "v2.5-20250123",
        "texture":         True,
        "texture_quality": "detailed",
        "pbr":             True,
        "auto_scale":      True,
        "orientation":     "align_image",
    }
    
    try:
        async with httpx.AsyncClient(timeout=120) as client:  # Increased timeout
            r = await client.post(
                f"{TRIPO_BASE}/task",
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {TRIPO_API_KEY}"},
                json=payload,
            )
        
        if r.status_code != 200:
            error_msg = r.text
            logger.error(f"Tripo generate failed: {error_msg}")
            raise HTTPException(r.status_code, f"Tripo API error: {error_msg}")
        
        data = r.json()
        if data.get("code", -1) != 0:
            error_msg = data.get("message", "Unknown error")
            logger.error(f"Tripo error: {error_msg}")
            raise HTTPException(400, error_msg)
        
        task_id = data["data"]["task_id"]
        logger.info(f"Created Tripo task: {task_id}")
        return {"task_id": task_id}
    
    except httpx.TimeoutException:
        raise HTTPException(408, "Generate request timeout: Tripo server took too long")
    except Exception as e:
        logger.error(f"Generate error: {str(e)}")
        raise HTTPException(500, f"Generate error: {str(e)}")


# ── STEP 3: Poll task status (with exponential backoff) ────────────────
@app.get("/tripo/status/{task_id}")
async def tripo_status(task_id: str):
    max_retries = 3
    retry_delay = 2
    
    for attempt in range(max_retries):
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                r = await client.get(
                    f"{TRIPO_BASE}/task/{task_id}",
                    headers={"Authorization": f"Bearer {TRIPO_API_KEY}"},
                )
            
            if r.status_code == 200:
                data = r.json()
                if data.get("code", -1) != 0:
                    error_msg = data.get("message", "Status error")
                    logger.error(f"Tripo status error: {error_msg}")
                    raise HTTPException(400, error_msg)
                
                task     = data["data"]
                status   = task.get("status", "unknown")
                progress = task.get("progress", 0)
                glb_url  = None
                error    = task.get("error_msg")
                
                if status == "success":
                    output  = task.get("output", {})
                    model   = output.get("pbr_model") or output.get("model") or {}
                    # Handle case where model might be a string (URL) instead of dict
                    if isinstance(model, dict):
                        glb_url = model.get("url")
                    elif isinstance(model, str):
                        glb_url = model
                    else:
                        glb_url = None
                    
                    if not glb_url:
                        logger.error(f"No GLB URL in response: {output}")
                        return {"status": "error", "progress": 0, "error": "No model URL returned"}
                
                logger.info(f"Task {task_id}: {status} ({progress}%)")
                return {
                    "status": status,
                    "progress": progress,
                    "glb_url": glb_url,
                    "error": error
                }
            else:
                logger.warning(f"Status attempt {attempt+1}: HTTP {r.status_code}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(retry_delay)
                    retry_delay *= 2
                else:
                    raise HTTPException(r.status_code, f"Status check failed: {r.text}")
        
        except httpx.TimeoutException:
            if attempt < max_retries - 1:
                logger.warning(f"Status timeout, retrying...")
                await asyncio.sleep(retry_delay)
                retry_delay *= 2
            else:
                raise HTTPException(408, "Status check timeout after retries")
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Status error: {str(e)}")
            raise HTTPException(500, f"Status error: {str(e)}")
    
    raise HTTPException(500, "Max retries exceeded")


# ── STEP 4: Download GLB with retry logic ────────────────
@app.get("/tripo/download")
async def tripo_download(url: str):
    max_retries = 3
    retry_delay = 2
    
    for attempt in range(max_retries):
        try:
            # Use a very high timeout for large models with textures
            async with httpx.AsyncClient(timeout=600, follow_redirects=True) as client:  # 10 minutes
                logger.info(f"Downloading GLB from: {url} (attempt {attempt+1})")
                r = await client.get(url)
            
            if r.status_code == 200:
                logger.info(f"Downloaded {len(r.content)} bytes")
                return StreamingResponse(
                    io.BytesIO(r.content),
                    media_type="model/gltf-binary",
                    headers={
                        "Content-Disposition": "attachment; filename=model.glb",
                        "Content-Length": str(len(r.content)),
                        "Access-Control-Allow-Origin": "*",
                    },
                )
            else:
                logger.warning(f"Download attempt {attempt+1}: HTTP {r.status_code}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(retry_delay)
                else:
                    raise HTTPException(400, f"Failed to download GLB (HTTP {r.status_code})")
        
        except httpx.TimeoutException:
            logger.warning(f"Download timeout, retrying...")
            if attempt < max_retries - 1:
                await asyncio.sleep(retry_delay)
            else:
                raise HTTPException(408, "Download timeout after retries: GLB is too large or Tripo CDN is slow")
        except Exception as e:
            logger.error(f"Download error: {str(e)}")
            if attempt < max_retries - 1:
                await asyncio.sleep(retry_delay)
            else:
                raise HTTPException(500, f"Download error: {str(e)}")
    
    raise HTTPException(500, "Max download retries exceeded")


# ── Optional: local TripoSR ────────────────────────
@app.post("/reconstruct")
async def reconstruct(file: UploadFile = File(...), remove_bg: bool = True, resolution: int = 256):
    if triposr_model is None:
        raise HTTPException(503, "TripoSR not loaded. Use /tripo/* for cloud reconstruction.")
    import torch
    from PIL import Image
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(400, "Invalid image")
    loop = asyncio.get_event_loop()
    def process():
        try:
            from rembg import remove
            buf = io.BytesIO(); image.save(buf, "PNG")
            res = Image.open(io.BytesIO(remove(buf.getvalue()))).convert("RGBA")
            bg = Image.new("RGB", res.size, (255,255,255)); bg.paste(res, mask=res.split()[3]); return bg.resize((512,512))
        except Exception:
            return image.convert("RGB").resize((512,512))
    processed = await loop.run_in_executor(None, process) if remove_bg else image.convert("RGB").resize((512,512))
    def run_tsr(img):
        with torch.no_grad():
            codes = triposr_model([img], device=DEVICE)
        return triposr_model.extract_mesh(codes, resolution=resolution)[0]
    mesh = await loop.run_in_executor(None, run_tsr, processed)
    out = OUTPUT_DIR / f"{uuid.uuid4()}.glb"
    mesh.export(str(out))
    return FileResponse(str(out), media_type="model/gltf-binary", filename="reconstruction.glb",
                        headers={"Access-Control-Allow-Origin": "*"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
