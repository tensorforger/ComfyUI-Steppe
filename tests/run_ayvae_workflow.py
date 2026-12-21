"""
Queues an AyVAE encode / decode workflow on a running ComfyUI (default 127.0.0.1:8199) and waits for it.

Usage: python tests/run_ayvae_workflow.py [server] [input image] [large]
With "large" (for very large images): one tiled RGBA encode, then RGBA decodes with all efforts (no untiled runs).
"""

import json
import sys
import time
import urllib.request

SERVER = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1:8199"
IMAGE = sys.argv[2] if len(sys.argv) > 2 else "ayvae_test/rgba_1536x1036.png"
LARGE = len(sys.argv) > 3 and sys.argv[3] == "large"


def node(class_type: str, **inputs) -> dict:
    return {"class_type": class_type, "inputs": inputs}


prompt = {
    "1": node("LoadImage", image=IMAGE),
    "2": node("SteppeLoadAyVAE", vae_name="ayvae_2d.safetensors", dtype="auto"),
    "3": node("SteppeAyVAEEncode", ayvae=["2", 0], image=["1", 0], encode_alpha=True, tiled=True, tile_size=0, mask=["1", 1]),
    "4": node("SteppeAyVAEEncode", ayvae=["2", 0], image=["1", 0], encode_alpha=True, tiled=False, tile_size=0, mask=["1", 1]),
}
if LARGE:
    del prompt["4"]
next_id = 10
for effort in ("low", "medium", "high"):
    for label, latent, tiled in (("tiled", "3", True),) if LARGE else (("tiled", "3", True), ("untiled", "4", False)):
        decode, save = str(next_id), str(next_id + 1)
        next_id += 2
        prompt[decode] = node("SteppeAyVAEDecode", ayvae=["2", 0], samples=[latent, 0], effort=effort, decode_alpha=True, tiled=tiled, tile_size=0)
        prompt[save] = node("SaveImage", images=[decode, 0], filename_prefix=f"ayvae_test/rgba_{effort}_{label}")
prompt["90"] = node("SteppeAyVAEDecode", ayvae=["2", 0], samples=["3", 0], effort="high", decode_alpha=False, tiled=True, tile_size=512, compile=True)
prompt["91"] = node("SaveImage", images=["90", 0], filename_prefix="ayvae_test/rgb_high_tile512")

request = urllib.request.Request(f"http://{SERVER}/prompt", data=json.dumps({"prompt": prompt}).encode(), headers={"Content-Type": "application/json"})
prompt_id = json.load(urllib.request.urlopen(request))["prompt_id"]
start = time.time()
while True:
    history = json.load(urllib.request.urlopen(f"http://{SERVER}/history/{prompt_id}"))
    if prompt_id in history:
        status = history[prompt_id]["status"]
        print(json.dumps({"status": status["status_str"], "seconds": round(time.time() - start, 1)}))
        for message in status.get("messages", []):
            if message[0] == "execution_error":
                print(message[1]["exception_message"], message[1]["traceback"][-3:])
        for output in history[prompt_id]["outputs"].values():
            for image in output.get("images", []):
                print(image["subfolder"] + "/" + image["filename"])
        break
    time.sleep(1)
