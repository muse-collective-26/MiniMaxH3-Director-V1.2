
import base64
import io as _io
import json
import logging
import math
import gc
import os
import re
import tempfile
import uuid

import av
import comfy.samplers
import comfy.utils
import folder_paths
import numpy as np
import torch
from PIL import Image
from aiohttp import web
from server import PromptServer

from comfy_extras.nodes_minimax_h3 import (
    MiniMaxH3ReferenceToVideo, MiniMaxH3ImageToVideo, MiniMaxH3SigmaShift, align_frame_count,
    CANVAS_MULTIPLE, _resize, REF_IMAGE_SHORT_EDGE,
)
from .muse_minimax_hybrid_conditioning import MiniMaxH3HybridRefAndKeyframe
from comfy_extras.nodes_resolution import AspectRatio, ASPECT_RATIOS
from comfy_execution.graph import ExecutionBlocker
import node_helpers

log = logging.getLogger(__name__)


def _long_form_root():
    root = os.path.join(folder_paths.get_user_directory(), "MuseMinimaxDirector", "long_form_projects")
    os.makedirs(root, exist_ok=True)
    return root


def _safe_project_id(value):
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", str(value or "").strip()).strip("-")[:80]


def _project_dir(project_id):
    clean = _safe_project_id(project_id)
    if not clean:
        raise ValueError("A long-form project must be named and saved before rendering.")
    return os.path.join(_long_form_root(), clean)


def _atomic_json(path, value):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
    os.replace(tmp, path)


def _read_project(project_id):
    path = os.path.join(_project_dir(project_id), "project.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Long-form project '{project_id}' has not been saved.")
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@PromptServer.instance.routes.get("/muse_minimax_director_v1_4/long_form_projects")
async def _list_long_form_projects(request):
    projects = []
    for name in sorted(os.listdir(_long_form_root())):
        try:
            data = _read_project(name)
            projects.append({
                "project_id": name,
                "name": data.get("name") or name,
                "completed_chunk": int(data.get("completed_chunk") or 0),
                "updated_at": data.get("updated_at"),
            })
        except Exception:
            continue
    return web.json_response({"projects": projects})


@PromptServer.instance.routes.post("/muse_minimax_director_v1_4/save_long_form_project")
async def _save_long_form_project_route(request):
    try:
        body = await request.json()
        display_name = str(body.get("name") or "Untitled Lip Sync Project").strip()
        project_id = _safe_project_id(body.get("project_id")) or f"project-{uuid.uuid4().hex[:10]}"
        directory = _project_dir(project_id)
        os.makedirs(os.path.join(directory, "completed_chunks"), exist_ok=True)
        try:
            old = _read_project(project_id)
        except Exception:
            old = {}
        record = {
            "version": 1,
            "project_id": project_id,
            "name": display_name,
            "timeline": body.get("timeline") or {},
            "widgets": body.get("widgets") or {},
            "completed_chunk": int(old.get("completed_chunk") or 0),
            "resume_metadata": old.get("resume_metadata") or {},
            "updated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        }
        _atomic_json(os.path.join(directory, "project.json"), record)
        return web.json_response({"ok": True, "project": record})
    except Exception as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)


@PromptServer.instance.routes.post("/muse_minimax_director_v1_4/load_long_form_project")
async def _load_long_form_project_route(request):
    try:
        body = await request.json()
        return web.json_response({"ok": True, "project": _read_project(body.get("project_id"))})
    except Exception as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=404)


def _latent_parts_for_save(latent):
    samples = latent["samples"]
    parts = list(samples.unbind()) if hasattr(samples, "unbind") else list(samples)
    return [part.detach().to(device="cpu", dtype=torch.float16).contiguous() for part in parts[:2]]


def _latent_from_saved_parts(parts):
    import comfy.nested_tensor
    return {"samples": comfy.nested_tensor.NestedTensor(tuple(part.float() for part in parts))}


def _load_long_form_checkpoint(project_id):
    path = os.path.join(_project_dir(project_id), "resume_checkpoint.pt")
    if not os.path.isfile(path):
        raise FileNotFoundError("No continuation checkpoint exists for this project yet.")
    return torch.load(path, map_location="cpu", weights_only=False)


def _save_long_form_progress(project_id, completed_chunk, latent, tail_frames, grid_overrun,
                             chunk_frames, chunk_audio, metadata):
    directory = _project_dir(project_id)
    os.makedirs(os.path.join(directory, "completed_chunks"), exist_ok=True)
    chunk_path = os.path.join(directory, "completed_chunks", f"chunk_{completed_chunk:04d}.pt")
    chunk_tmp = chunk_path + ".tmp"
    torch.save({
        "chunk": int(completed_chunk),
        "frames": chunk_frames.detach().to(device="cpu", dtype=torch.float16).contiguous(),
        "audio": chunk_audio["waveform"].detach().to(device="cpu", dtype=torch.float32).contiguous(),
        "sample_rate": int(chunk_audio["sample_rate"]),
    }, chunk_tmp)
    os.replace(chunk_tmp, chunk_path)
    checkpoint_path = os.path.join(directory, "resume_checkpoint.pt")
    checkpoint_tmp = checkpoint_path + ".tmp"
    torch.save({
        "completed_chunk": int(completed_chunk),
        "latent_parts": _latent_parts_for_save(latent),
        "tail_frames": tail_frames.detach().to(device="cpu", dtype=torch.float16).contiguous(),
        "grid_overrun": int(grid_overrun),
        "metadata": metadata,
    }, checkpoint_tmp)
    os.replace(checkpoint_tmp, checkpoint_path)
    project = _read_project(project_id)
    project["completed_chunk"] = int(completed_chunk)
    project["resume_metadata"] = metadata
    project["updated_at"] = __import__("datetime").datetime.now().isoformat(timespec="seconds")
    _atomic_json(os.path.join(directory, "project.json"), project)


_MUSE_MINIMAX_PROVIDER_DEFAULTS = {
    "ollama": {"url": "http://127.0.0.1:11434", "model": "huihui_ai/qwen3.5-abliterated:2b"},
    "lmstudio": {"url": "http://127.0.0.1:1234", "model": ""},
    "custom": {"url": "", "model": ""},
    "gemini": {"url": "https://generativelanguage.googleapis.com/v1beta/openai", "model": "gemini-2.5-flash"},
}

_MUSE_MINIMAX_ANALYZE_PROMPT = (
    "Look at the image and write exactly one sentence describing it, in the form: a short "
    "identity noun phrase, then a comma, then a detail clause of distinguishing features.\n\n"
    "If the image shows the same subject repeated across a grid or multiple panels — a "
    "character turnaround/reference sheet with several poses, angles, or close-ups of one "
    "person — describe that ONE subject as a single coherent person, based on what's "
    "consistent across every panel.\n\n"
    "Describe only the subject itself — never the background, backdrop, studio setting, "
    "location, or how they are posed or positioned in the photo. This applies to every image, "
    "not just grids: a plain white backdrop, a bedroom, a street, a specific pose or camera "
    "angle are all part of how this particular reference photo happens to be taken, not part of "
    "the subject's own appearance, and must never appear in the description — regardless of "
    "whether the subject is clothed or nude.\n\n"
    "If the main subject is a person/character, the identity phrase should be something like "
    "'the young woman' or 'the man with the beard', and the detail clause should cover, "
    "concisely: hair (color, length, style), skin tone if distinctive, build, and — if clothed "
    "— everything they're wearing from head to toe: top, bottom, footwear, and any accessories "
    "such as jewelry, hats, bags, or glasses. If the subject is nude, say so plainly as part of "
    "the detail clause instead of describing clothing. Only include what's actually visible; "
    "skip any category that isn't shown (e.g. no visible footwear) rather than guessing or "
    "inventing one. If the main subject IS a place or setting — the image itself is a "
    "background/location reference, not a person or object photographed in front of one — the "
    "identity phrase should be something like 'the coffee-shop environment' or 'the rooftop at "
    "night', and the detail clause should cover the distinctive fixtures, colors, and lighting. "
    "If it's an object, the identity phrase should name it, and the detail clause should cover "
    "its shape, color, material, and distinctive details. Do not start with 'a photo of' or "
    "similar. Do not state which category you chose. Output only the single sentence, nothing "
    "else."
)


def _muse_minimax_resolve_provider(data):
    provider = (data.get("provider") or "ollama").lower()
    defs = _MUSE_MINIMAX_PROVIDER_DEFAULTS.get(provider, _MUSE_MINIMAX_PROVIDER_DEFAULTS["ollama"])
    base_url = (data.get("base_url") or defs["url"]).rstrip("/")
    model = data.get("model") or defs["model"]
    return provider, base_url, model


async def _muse_minimax_call_vlm(provider, base_url, model_name, system_prompt, image_b64_list):
    import aiohttp

    cleaned_b64_list = []
    for b64 in (image_b64_list or []):
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        cleaned_b64_list.append(b64)

    if provider in ("lmstudio", "custom") and not model_name:
        return False, f"No model name set for {provider}. Enter your loaded model's name."

    try:
        async with aiohttp.ClientSession() as session:
            if provider == "ollama":
                payload = {
                    "model": model_name, "prompt": system_prompt,
                    "images": cleaned_b64_list, "stream": False, "keep_alive": 0,
                }
                async with session.post(f"{base_url}/api/generate", json=payload, timeout=120) as response:
                    if response.status != 200:
                        err_txt = await response.text()
                        return False, f"Ollama HTTP {response.status}: {err_txt}"
                    resp_json = await response.json()
                    generated_text = (resp_json.get("response") or "").strip()
            elif provider == "gemini":
                api_key = os.environ.get("GEMINI_API_KEY")
                if not api_key:
                    return False, "GEMINI_API_KEY environment variable is not set. Set it and restart ComfyUI."
                content = [{"type": "text", "text": system_prompt}]
                for b64 in cleaned_b64_list:
                    content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                payload = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": content}],
                    "max_tokens": 4096, "stream": False, "reasoning_effort": "none",
                }
                headers = {"Authorization": f"Bearer {api_key}"}
                async with session.post(f"{base_url}/chat/completions", json=payload, headers=headers, timeout=120) as response:
                    if response.status != 200:
                        err_txt = await response.text()
                        return False, f"Gemini HTTP {response.status}: {err_txt}"
                    resp_json = await response.json()
                    try:
                        msg = resp_json["choices"][0]["message"]
                        generated_text = (msg.get("content") or "").strip()
                    except (KeyError, IndexError, TypeError):
                        return False, "Unexpected response shape from Gemini."
            else:
                content = [{"type": "text", "text": system_prompt}]
                for b64 in cleaned_b64_list:
                    content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                payload = {
                    "model": model_name,
                    "messages": [{"role": "user", "content": content}],
                    "max_tokens": 4096, "stream": False,
                }
                async with session.post(f"{base_url}/v1/chat/completions", json=payload, timeout=120) as response:
                    if response.status != 200:
                        err_txt = await response.text()
                        return False, f"{provider} HTTP {response.status}: {err_txt}"
                    resp_json = await response.json()
                    try:
                        msg = resp_json["choices"][0]["message"]
                        generated_text = (msg.get("content") or "").strip()
                        if not generated_text:
                            generated_text = (msg.get("reasoning_content") or "").strip()
                    except (KeyError, IndexError, TypeError):
                        return False, f"Unexpected response shape from {provider}."
    except aiohttp.ClientConnectorError:
        return False, f"Could not connect to {provider} at {base_url}. Make sure the server is running and reachable."

    if "<think>" in generated_text:
        generated_text = generated_text.split("</think>")[-1].strip()
    return True, generated_text


_MUSE_MINIMAX_SCENE_ANCHOR_PROMPT = (
    "Look at this image, a single frame from a video. Write a short paragraph (2-4 sentences) "
    "establishing the scene as it already exists, for someone about to describe a new person or "
    "action being added into it. Describe: the environment/setting itself, the key objects, "
    "furniture, or fixtures visible and roughly where they are positioned relative to each other "
    "(e.g. 'to the left of', 'behind', 'immediately next to'), the dominant colors and materials, "
    "and the lighting. If a person is already visible in the frame, mention them and their exact "
    "position too, since new content will need to be placed correctly relative to them. Do not "
    "describe any action, motion, or story — only the static scene as it exists in this one frame. "
    "Do not start with 'This image shows' or similar. Output only the paragraph, nothing else."
)


@PromptServer.instance.routes.post("/muse_minimax_director_v1_4/analyze_scene_anchor")
async def muse_minimax_analyze_scene_anchor_endpoint(request):
    try:
        data = await request.json()
        image_b64 = data.get("image_b64", "")
        provider, base_url, model_name = _muse_minimax_resolve_provider(data)

        if provider == "off":
            return web.json_response({"status": "error", "message": "Analyze is set to Off / Manual."})
        if not image_b64:
            return web.json_response({"status": "error", "message": "No frame provided for analysis."})

        b64_list = image_b64 if isinstance(image_b64, list) else [image_b64]

        log.info("[MuseMinimaxDirector] Analyzing scene anchor frame via %s (%s, model '%s')...",
                 provider, base_url, model_name)

        ok, result = await _muse_minimax_call_vlm(provider, base_url, model_name, _MUSE_MINIMAX_SCENE_ANCHOR_PROMPT, b64_list)
        if not ok:
            return web.json_response({"status": "error", "message": result})

        log.info("[MuseMinimaxDirector] Scene anchor analysis complete: %s", result)
        return web.json_response({"status": "success", "description": result})

    except Exception as e:
        log.error("[MuseMinimaxDirector] Failed to analyze scene anchor: %s", e)
        return web.json_response({"status": "error", "message": str(e)}, status=500)


@PromptServer.instance.routes.post("/muse_minimax_director_v1_4/analyze_character")
async def muse_minimax_analyze_character_endpoint(request):
    try:
        data = await request.json()
        image_b64 = data.get("image_b64", "")
        char_index = int(data.get("char_index", 0))
        provider, base_url, model_name = _muse_minimax_resolve_provider(data)

        if provider == "off":
            return web.json_response({"status": "error", "message": "Analyze is set to Off / Manual."})
        if not image_b64:
            return web.json_response({"status": "error", "message": "No image provided for analysis."})

        b64_list = image_b64 if isinstance(image_b64, list) else [image_b64]

        log.info("[MuseMinimaxDirector] Analyzing reference %d via %s (%s, model '%s')...",
                 char_index + 1, provider, base_url, model_name)

        ok, result = await _muse_minimax_call_vlm(provider, base_url, model_name, _MUSE_MINIMAX_ANALYZE_PROMPT, b64_list)
        if not ok:
            return web.json_response({"status": "error", "message": result})

        log.info("[MuseMinimaxDirector] Reference analysis complete: %s", result)
        return web.json_response({"status": "success", "description": result})

    except Exception as e:
        log.error("[MuseMinimaxDirector] Failed to analyze reference: %s", e)
        return web.json_response({"status": "error", "message": str(e)}, status=500)

MODE_REFERENCE = "Reference (Omni) — up to 7 images, 3 videos, 3 audio"
MODE_FIRST_LAST = "First/Last Frame — zero, one, or two frame images"
MODE_HYBRID = "Hybrid — First/Last Frame + References"

_CHUNK_CONTINUITY_REF_FRAMES = 48

_KEYFRAME_INJECTION_FRAMES = 22

MAX_CHARACTER_SLOTS = 8
ASPECT_RATIO_OPTIONS = [a.value for a in AspectRatio]
SEED_HUNT_SEED_STRIDE = 1_000_003


def _execute_comfy_node(node_class, **kwargs):
    if hasattr(node_class, "execute"):
        return node_class.execute(**kwargs)
    fn_name = getattr(node_class, "FUNCTION", None)
    instance = node_class()
    if fn_name and hasattr(instance, fn_name):
        return getattr(instance, fn_name)(**kwargs)
    raise RuntimeError(f"Could not determine how to execute node {node_class!r}")


def _unpack_node_result(out):
    if out is None:
        return ()
    for attr in ("result", "args", "values", "outputs"):
        if hasattr(out, attr):
            val = getattr(out, attr)
            if callable(val):
                try:
                    val = val()
                except Exception:
                    continue
            if isinstance(val, (tuple, list)):
                return tuple(val)
    if isinstance(out, (tuple, list)):
        return tuple(out)
    if isinstance(out, dict) and isinstance(out.get("result"), (tuple, list)):
        return tuple(out["result"])
    return (out,)


def _copy_av_latent_to_cpu(latent: dict):
    samples = latent["samples"]
    if hasattr(samples, "unbind"):
        parts = list(samples.unbind())
    elif isinstance(samples, (tuple, list)):
        parts = list(samples)
    else:
        raise ValueError(f"Expected a joint H3 AV latent, got {type(samples)!r}")
    if len(parts) < 2:
        raise ValueError("Expected joint H3 video and audio latent streams")
    import comfy.nested_tensor
    cpu_parts = tuple(part.detach().to(device="cpu").clone() for part in parts[:2])
    return {"samples": comfy.nested_tensor.NestedTensor(cpu_parts)}


def _resolve_resolution(aspect_ratio: str, megapixels: float, multiple: int):
    """Exact port of the stock ResolutionSelector node's own formula."""
    w_ratio, h_ratio = ASPECT_RATIOS[AspectRatio(aspect_ratio)]
    total_pixels = megapixels * 1024 * 1024
    scale = math.sqrt(total_pixels / (w_ratio * h_ratio))
    width = round(w_ratio * scale / multiple) * multiple
    height = round(h_ratio * scale / multiple) * multiple
    return width, height


def _fit_image_to_target(tensor: torch.Tensor, target_w: int, target_h: int, method: str) -> torch.Tensor:
    if tensor is None:
        return None
    if str(method or "").strip().lower() == "original":
        return tensor
    n, h, w, c = tensor.shape
    if h == target_h and w == target_w:
        return tensor
    chw = tensor.permute(0, 3, 1, 2)
    if method == "stretch":
        resized = torch.nn.functional.interpolate(chw, size=(target_h, target_w), mode="bilinear", align_corners=False)
        return resized.permute(0, 2, 3, 1).clamp(0, 1)
    scale = max(target_w / w, target_h / h) if method == "crop" else min(target_w / w, target_h / h)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    resized = torch.nn.functional.interpolate(chw, size=(new_h, new_w), mode="bilinear", align_corners=False)
    resized = resized.permute(0, 2, 3, 1).clamp(0, 1)
    if method == "crop":
        top = max(0, (new_h - target_h) // 2)
        left = max(0, (new_w - target_w) // 2)
        return resized[:, top:top + target_h, left:left + target_w, :]
    canvas = torch.zeros((n, target_h, target_w, c), dtype=resized.dtype)
    top = max(0, (target_h - new_h) // 2)
    left = max(0, (target_w - new_w) // 2)
    canvas[:, top:top + new_h, left:left + new_w, :] = resized
    return canvas


def _fit_reference_image(tensor: torch.Tensor, target_w: int, target_h: int, fit: str) -> torch.Tensor:
    fit = str(fit or "original").strip().lower()
    if fit == "original":
        return tensor
    if fit not in ("crop", "pad", "stretch"):
        return tensor
    return _fit_image_to_target(tensor, target_w, target_h, fit)


def _load_image_source(b64_or_url: str, filename: str = "") -> torch.Tensor:
    if not b64_or_url:
        return None
    try:
        b64_str = b64_or_url
        if "," in b64_str:
            b64_str = b64_str.split(",", 1)[1]
        img_bytes = base64.b64decode(b64_str)
        img = Image.open(_io.BytesIO(img_bytes)).convert("RGB")
        arr = np.array(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0)
    except Exception as e:
        log.warning("[MuseMinimaxDirector] Could not decode reference image %s: %s", filename, e)
        return None


def _load_character_image(entry: dict):
    if entry.get("file"):
        file_path = _resolve_path(entry["file"])
        if not file_path or not os.path.exists(file_path):
            log.warning("[MuseMinimaxDirector] Reference image not found: %s", entry.get("name", entry.get("file", "")))
            return None
        try:
            img = Image.open(file_path).convert("RGB")
            arr = np.array(img, dtype=np.float32) / 255.0
            return torch.from_numpy(arr).unsqueeze(0)
        except Exception as e:
            log.warning("[MuseMinimaxDirector] Could not load reference image %s: %s", entry.get("name", ""), e)
            return None
    if entry.get("image_b64"):
        return _load_image_source(entry["image_b64"], entry.get("name", ""))
    return None


def _parse_timeline(timeline_data: str) -> dict:
    try:
        data = json.loads(timeline_data) if timeline_data and timeline_data.strip() else {}
    except Exception as e:
        log.warning("[MuseMinimaxDirector] Could not parse timeline_data: %s", e)
        data = {}
    data.setdefault("characters", [])
    data.setdefault("chunks", [])
    data.setdefault("refVideos", [])
    data.setdefault("refAudios", [])
    data.setdefault("locations", [])
    legacy_bg = data.get("background")
    if not data["locations"] and legacy_bg and (legacy_bg.get("file") or legacy_bg.get("image_b64")):
        data["locations"] = [{**legacy_bg, "chunk": 1}]
    if "firstFrameImage" not in data:
        legacy_first = data.get("hybridFirstFrame")
        data["firstFrameImage"] = (
            legacy_first
            if legacy_first and (legacy_first.get("file") or legacy_first.get("image_b64"))
            else None
        )
    if "lastFrameImage" not in data:
        legacy_last = data.get("hybridLastFrame")
        data["lastFrameImage"] = (
            legacy_last
            if legacy_last and (legacy_last.get("file") or legacy_last.get("image_b64"))
            else None
        )
    data.setdefault("guideImages", [])
    return data


def _resolve_path(rel: str) -> str:
    if not rel:
        return ""
    input_dir = folder_paths.get_input_directory()
    for base in (input_dir, os.path.join(input_dir, "musedirector"), os.path.join(input_dir, "muse")):
        p = os.path.join(base, os.path.basename(rel))
        if os.path.exists(p):
            return p
    p = os.path.join(input_dir, rel)
    return p if os.path.exists(p) else ""


def _load_ref_video_tensor(entry: dict, max_frames: int = 200):
    file_path = _resolve_path(entry.get("file", ""))
    if not file_path or not os.path.exists(file_path):
        log.warning("[MuseMinimaxDirector] Reference video not found: %s", entry.get("fileName", entry.get("file", "")))
        return None
    start_sec = float(entry.get("trimStartSec", 0) or 0)
    end_sec = entry.get("trimEndSec")
    TARGET_FPS = 24.0
    frame_interval = 1.0 / TARGET_FPS
    frames = []
    try:
        with av.open(file_path) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            if end_sec is not None:
                hard_cap = min(1800, int((float(end_sec) - start_sec) * TARGET_FPS) + 8)
            else:
                hard_cap = max_frames
            if stream.time_base:
                seek_pts = int(max(0, start_sec - 0.5) / float(stream.time_base))
            else:
                seek_pts = int(max(0, start_sec - 0.5) * av.time_base)
            container.seek(seek_pts, stream=stream, backward=True)
            next_target_time = start_sec
            for frame in container.decode(stream):
                frame_time = frame.time
                if frame_time is None and frame.pts is not None and stream.time_base:
                    frame_time = float(frame.pts * stream.time_base)
                if frame_time is None:
                    frame_time = 0.0
                if frame_time < start_sec - 0.01:
                    continue
                if end_sec is not None and frame_time > float(end_sec):
                    break
                while frame_time >= next_target_time - 1e-6:
                    frames.append(frame.to_ndarray(format="rgb24"))
                    next_target_time += frame_interval
                    if len(frames) >= hard_cap:
                        break
                if len(frames) >= hard_cap:
                    break
    except Exception as exc:
        log.warning("[MuseMinimaxDirector] Reference video decode error (%s): %s", entry.get("fileName", ""), exc)
        return None
    if not frames:
        return None
    frames_np = np.array(frames, dtype=np.float32) / 255.0
    return torch.from_numpy(frames_np)


def _load_ref_audio_clip(entry: dict, target_sr: int = 44100):
    file_path = _resolve_path(entry.get("file", ""))
    if not file_path or not os.path.exists(file_path):
        log.warning("[MuseMinimaxDirector] Reference audio not found: %s", entry.get("fileName", entry.get("file", "")))
        return None
    start_sec = float(entry.get("trimStartSec", 0) or 0)
    end_sec = entry.get("trimEndSec")
    try:
        clip_frames = []
        with av.open(file_path) as container:
            if not container.streams.audio:
                return None
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="fltp", layout="stereo", rate=target_sr)
            for frame in container.decode(stream):
                for rf in resampler.resample(frame):
                    clip_frames.append(torch.from_numpy(rf.to_ndarray()))
            for rf in resampler.resample(None):
                clip_frames.append(torch.from_numpy(rf.to_ndarray()))
        if not clip_frames:
            return None
        waveform = torch.cat(clip_frames, dim=1)
        start_sample = max(0, min(int(start_sec * target_sr), waveform.shape[1]))
        end_sample = waveform.shape[1] if end_sec is None else max(start_sample, min(int(float(end_sec) * target_sr), waveform.shape[1]))
        trimmed = waveform[:, start_sample:end_sample]
        if trimmed.shape[1] == 0:
            return None
        return {"waveform": trimmed.unsqueeze(0), "sample_rate": target_sr}
    except Exception as exc:
        log.warning("[MuseMinimaxDirector] Reference audio decode error (%s): %s", entry.get("fileName", ""), exc)
        return None


def _build_character_subjects(tdata: dict, target_w: int, target_h: int, resize_method: str):
    characters = tdata.get("characters", [])[:MAX_CHARACTER_SLOTS]

    ref_images = {}
    subject_lines = []
    retention_meta = []
    subject_number_by_char_index = {}

    for idx, ch in enumerate(characters):
        if not ch or not (ch.get("file") or ch.get("image_b64")):
            continue
        tensor = _load_character_image(ch)
        if tensor is None:
            continue
        tensor = _fit_reference_image(tensor, target_w, target_h, ch.get("fit", "original"))
        slot = len(ref_images)
        ref_images[f"ref_image_{slot}"] = tensor
        picture_n = slot + 1
        subject_n = len(subject_lines) + 1
        subject_number_by_char_index[idx] = subject_n
        desc = (ch.get("description") or "").strip()
        if desc:
            subject_lines.append(f"<Subject {subject_n}> is {desc} (from `<Picture {picture_n}>`).")
        else:
            subject_lines.append(f"<Subject {subject_n}> is the subject shown in `<Picture {picture_n}>`.")
        retention = ch.get("retention") or "fully_preserved"
        retention_meta.append((subject_n, picture_n, retention))

    return ref_images, subject_lines, retention_meta, subject_number_by_char_index


def _resolve_location_for_chunk(locations: list, chunk_number: int):
    if not locations:
        return None
    best = None
    best_chunk = -1
    for loc in locations:
        if not loc or not (loc.get("file") or loc.get("image_b64")):
            continue
        loc_chunk = int(loc.get("chunk") or 1)
        if loc_chunk <= chunk_number and loc_chunk > best_chunk:
            best = loc
            best_chunk = loc_chunk
    if best is not None:
        return best
    for loc in locations:
        if loc and (loc.get("file") or loc.get("image_b64")):
            return loc
    return None


def _build_keyframe_alignment_line(has_first: bool, has_last: bool, last_shot_num: int, chunk_duration: float) -> str:
    end_ts = _format_timestamp(chunk_duration)
    if has_first and has_last:
        return (
            f"How the reference pictures align with the target video — `<Picture 1>` "
            f"(from [Shot 1]) aligns with the 0.00-second mark; `<Picture 2>` "
            f"(from [Shot {last_shot_num}]) aligns with the {end_ts} mark."
        )
    if has_first:
        return (
            f"For the target video, at 0.00 seconds into the target video, `<Picture 1>` "
            f"(from [Shot 1]) is fully referenced."
        )
    if has_last:
        return (
            f"How the reference pictures align with the target video — `<Picture 1>` "
            f"(from [Shot {last_shot_num}]) aligns with the {end_ts} mark."
        )
    return ""


def _build_base_mode_shot_lines(chunk_segments: list, chunk_start_sec: float, dialogue_language: str) -> tuple:
    shot_lines = []
    shot_idx = 0
    speaker_assign = {}
    for seg in chunk_segments:
        text = (seg.get("prompt") or "").strip()
        if not text:
            continue
        shot_idx += 1
        line_speakers = _seg_dialogue_speaker_indices(seg)
        if line_speakers is not None:
            text = _wrap_dialogue(
                text, dialogue_language,
                [(idx + 1) if isinstance(idx, int) else None for idx in line_speakers],
            )
        else:
            speaker_idxs = _seg_speaker_indices(seg)
            s_n = None
            if len(speaker_idxs) == 1:
                char_idx = speaker_idxs[0]
                s_n = speaker_assign.setdefault(char_idx, len(speaker_assign) + 1)
            text = _wrap_dialogue(text, dialogue_language)
            if s_n and "<d>" in text:
                text = text.rstrip() + f" (S{s_n})"
        if shot_idx == 1:
            shot_lines.append(f"[Shot 1] {text}")
        else:
            start_in_chunk = max(0.0, seg.get("_abs_start", 0.0) - chunk_start_sec)
            shot_lines.append(f"[Shot {shot_idx}] At {_format_timestamp(start_in_chunk)}, {text}")
    return shot_lines, shot_idx


def _assemble_base_mode_prompt(keyframe_line: str, style_line: str, shot_lines: list,
                                soundscape_text: str, music_text: str) -> str:
    desc_lines = ([keyframe_line] if keyframe_line else []) + ([style_line] if style_line else []) + shot_lines
    parts = []
    if desc_lines:
        parts.append("integrated_multimodal_description:\n" + "\n".join(desc_lines))
    parts.append("overall_soundscape:\n" + (soundscape_text.strip() if soundscape_text else "N/A"))
    parts.append("non_diegetic_music:\n" + (music_text.strip() if music_text else "N/A"))
    return "\n\n".join(parts)


_DIALOGUE_RE = re.compile(r'"([^"]*)"')
_REPEATED_PUNCT_RE = re.compile(r'([.!?,])\1+')
_DECORATIVE_RE = re.compile(r'[~]{2,}|[*_#]+')


def _collapse_repeated_punct(m: "re.Match") -> str:
    ch = m.group(1)
    if ch == '.' and len(m.group(0)) >= 3:
        return '...'
    return ch


def _format_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    minutes = int(seconds // 60)
    remainder = seconds - minutes * 60
    return f"{minutes:02d}:{remainder:06.3f}"


def _normalize_dialogue_text(text: str) -> str:
    text = text.strip()
    text = _DECORATIVE_RE.sub('', text)
    text = _REPEATED_PUNCT_RE.sub(_collapse_repeated_punct, text)
    text = text.rstrip(',').strip()
    if text and text[-1] not in '.!?':
        text += '.'
    return text


def _wrap_dialogue(text: str, language: str, speaker_ids: list | None = None,
                   subject_ids: list | None = None, audio_ids: list | None = None) -> str:
    quote_index = 0
    def _sub(m):
        nonlocal quote_index
        inner = _normalize_dialogue_text(m.group(1))
        tag = f"<d>[{language}] {inner}</d>"
        if speaker_ids is not None and quote_index < len(speaker_ids):
            speaker_id = speaker_ids[quote_index]
            if isinstance(speaker_id, int) and speaker_id > 0:
                subject_id = subject_ids[quote_index] if subject_ids is not None and quote_index < len(subject_ids) else None
                audio_id = audio_ids[quote_index] if audio_ids is not None and quote_index < len(audio_ids) else None
                if isinstance(subject_id, int) and subject_id > 0:
                    if isinstance(audio_id, int) and audio_id > 0:
                        tag = (
                            f"<Subject {subject_id}> (S{speaker_id}), using the voice timbre "
                            f"and measured delivery from <Audio {audio_id}>: {tag}"
                        )
                    else:
                        tag = f"<Subject {subject_id}> (S{speaker_id}): {tag}"
                else:
                    tag += f" (S{speaker_id})"
        quote_index += 1
        return tag
    return _DIALOGUE_RE.sub(_sub, text)


_SUBJECT_TAG_RE = re.compile(r'<Subject (\d+)>')


def _find_subject_shot_appearances(chunk_segments: list) -> dict:
    appearances = {}
    shot_num = 0
    for seg in chunk_segments:
        text = (seg.get("prompt") or "").strip()
        if not text:
            continue
        shot_num += 1
        for m in _SUBJECT_TAG_RE.finditer(text):
            n = int(m.group(1))
            shots = appearances.setdefault(n, [])
            if shot_num not in shots:
                shots.append(shot_num)
    return appearances


def _presence_phrase(subject_n: int, appearances: dict, total_shots: int) -> str:
    shots = appearances.get(subject_n, [])
    if not shots:
        return "(referenced in this shot)"
    if total_shots > 0 and len(shots) >= total_shots:
        return "(present throughout)"
    return "(appears in " + ", ".join(f"[Shot {s}]" for s in shots) + ")"


def _seg_speaker_indices(seg: dict) -> list:
    idxs = seg.get("speakerCharIdxs")
    if isinstance(idxs, list) and idxs:
        return idxs
    legacy = seg.get("speakerCharIdx")
    return [legacy] if legacy is not None else []


def _seg_dialogue_speaker_indices(seg: dict):
    entries = seg.get("dialogueSpeakers")
    if not isinstance(entries, list):
        return None
    result = []
    for entry in entries:
        idx = entry.get("speakerCharIdx") if isinstance(entry, dict) else entry
        result.append(idx if isinstance(idx, int) and idx >= 0 else None)
    return result


def _seg_all_speaker_indices(seg: dict) -> list:
    line_idxs = _seg_dialogue_speaker_indices(seg)
    if line_idxs is None:
        return _seg_speaker_indices(seg)
    return list(dict.fromkeys(idx for idx in line_idxs if isinstance(idx, int)))


def _build_summary_sentence(subject_tags: list, video_continuity_tag: str, carry_audio_tag: str) -> str:
    if not subject_tags:
        base = "The target video follows the shot description below."
    elif len(subject_tags) == 1:
        base = f"The target video shows {subject_tags[0]}."
    else:
        base = f"The target video shows {', '.join(subject_tags[:-1])} and {subject_tags[-1]}."
    extras = []
    if video_continuity_tag:
        extras.append(f"continuing directly from {video_continuity_tag}")
    if carry_audio_tag:
        extras.append(f"carrying {carry_audio_tag} forward")
    if extras:
        base = base.rstrip(".") + ", " + ", ".join(extras) + "."
    return base


_CHUNK_OVERRIDE_HEADER_RE = re.compile(
    r'^[\-‐-―]{2,}\s*Chunk\s+(\d+)\s*/\s*(\d+)\b',
    re.IGNORECASE,
)


def _select_chunk_from_prompt_override(prompt_override: str, chunk_idx: int, num_chunks: int) -> str:
    lines = prompt_override.splitlines()
    header_positions = []
    for i, line in enumerate(lines):
        m = _CHUNK_OVERRIDE_HEADER_RE.match(line.strip())
        if m:
            header_positions.append((i, int(m.group(1))))

    if not header_positions:
        return prompt_override.strip()

    segments = {}
    for i, (line_i, chunk_n) in enumerate(header_positions):
        seg_start = line_i + 1
        seg_end = header_positions[i + 1][0] if i + 1 < len(header_positions) else len(lines)
        segments[chunk_n] = "\n".join(lines[seg_start:seg_end]).strip()

    target_n = chunk_idx + 1
    if target_n in segments:
        return segments[target_n]

    highest_defined = max(segments.keys())
    log.warning(
        "[MuseMinimaxDirector] prompt_override has no '--- Chunk %d/%d ---' section for "
        "this chunk — reusing chunk %d's text instead.",
        target_n, num_chunks, highest_defined,
    )
    return segments[highest_defined]


def _assemble_six_section_prompt(subject_lines: list, summary_line: str, retention_lines: list,
                                  style_line: str, shot_lines: list,
                                  soundscape_text: str, music_text: str) -> str:
    parts = []
    if subject_lines:
        parts.append("subject_definitions:\n" + "\n".join(subject_lines))
    if summary_line:
        parts.append("summary:\n" + summary_line)
    if retention_lines:
        parts.append("retention_analysis:\n" + "\n".join(retention_lines))
    desc_lines = ([style_line] if style_line else []) + shot_lines
    if desc_lines:
        parts.append("detailed_description:\n" + "\n".join(desc_lines))
    parts.append("overall_soundscape:\n" + (soundscape_text.strip() if soundscape_text else "N/A"))
    parts.append("non_diegetic_music:\n" + (music_text.strip() if music_text else "N/A"))
    return "\n\n".join(parts)


def _bucket_segments_into_chunks(tdata: dict, duration_seconds: float, chunk_duration_seconds: float):
    chunk_size = max(0.5, chunk_duration_seconds)
    num_chunks = max(1, math.ceil(duration_seconds / chunk_size))

    bounds = []
    cursor = 0.0
    for i in range(num_chunks):
        end = duration_seconds if i == num_chunks - 1 else min(duration_seconds, cursor + chunk_size)
        bounds.append([cursor, end])
        cursor = end

    min_chunk_seconds = 4.0
    while len(bounds) > 1 and (bounds[-1][1] - bounds[-1][0]) < min_chunk_seconds:
        bounds[-2][1] = bounds[-1][1]
        bounds.pop()

    saved_chunks = tdata.get("chunks") or []
    buckets = []
    for i, (b_start, b_end) in enumerate(bounds):
        chunk_segments = list((saved_chunks[i].get("segments") if i < len(saved_chunks) else None) or [])
        chunk_dur = b_end - b_start
        total_weight = sum(float(s.get("weight", 1) or 1) for s in chunk_segments) or 1.0
        seg_cursor = b_start
        for seg in chunk_segments:
            seg["_abs_start"] = seg_cursor
            seg_cursor += (float(seg.get("weight", 1) or 1) / total_weight) * chunk_dur
        buckets.append(chunk_segments)

    chunk_lengths = [end - start for start, end in bounds]
    return buckets, chunk_lengths, bounds


_LATENT_UPSCALE_MODEL_FOLDER = "latent_upscale_models"
if _LATENT_UPSCALE_MODEL_FOLDER not in folder_paths.folder_names_and_paths:
    folder_paths.add_model_folder_path(
        _LATENT_UPSCALE_MODEL_FOLDER,
        os.path.join(folder_paths.models_dir, _LATENT_UPSCALE_MODEL_FOLDER),
    )


def _scan_latent_upscale_models():
    names = [
        name for name in folder_paths.get_filename_list(_LATENT_UPSCALE_MODEL_FOLDER)
        if os.path.splitext(name)[1].lower() in (".pth", ".safetensors")
    ]
    return names if names else [f"(place a model in ComfyUI/models/{_LATENT_UPSCALE_MODEL_FOLDER}/)"]


def _two_stage_snap_upscale_target(cur_h_latent: int, cur_w_latent: int, scale_by: float):
    """Target latent H/W for the mid-sampling video-latent upscale, snapped to
    H3's own canvas grid (CANVAS_MULTIPLE=32 px, i.e. 2 latent units — 16x VAE
    spatial downscale x 2x2 DiT patch — since the video latent downsamples
    pixels by 16 per _empty_av_latent in comfy_extras/nodes_minimax_h3.py).

    Ported directly from the reference "dual sampling" workflow's own upscale
    node (H3LatentUpscaleByJingchen573 / github.com/wjc573/
    ComfyUI-H3LatentUpscale-jingchen573's _calculate_aligned_size) — floors
    the SHORT axis to the grid (guaranteeing it never exceeds the requested
    scale), then derives the LONG axis's target from the short axis's own
    *actual* achieved scale, so aspect ratio is preserved by construction,
    while still capping the long axis so it never exceeds what the requested
    scale would give it either. Returns (target_h_latent, target_w_latent,
    effective_scale_x, effective_scale_y).
    """
    latent_alignment = max(1, CANVAS_MULTIPLE // 16)

    def floor_aligned(value):
        return max(latent_alignment, (int(value) // latent_alignment) * latent_alignment)

    if cur_w_latent >= cur_h_latent:
        long_in, short_in, long_is_width = cur_w_latent, cur_h_latent, True
    else:
        long_in, short_in, long_is_width = cur_h_latent, cur_w_latent, False

    short_out = floor_aligned(short_in * scale_by)
    short_effective_scale = short_out / short_in if short_in else scale_by
    ideal_long = long_in * short_effective_scale
    long_cap = floor_aligned(long_in * scale_by)

    lower = floor_aligned(ideal_long)
    upper = lower + latent_alignment
    candidates = {c for c in (lower, upper, long_cap) if latent_alignment <= c <= long_cap}
    if not candidates:
        candidates = {max(latent_alignment, long_cap)}
    long_out = min(candidates, key=lambda c: (abs(c - ideal_long), c))

    tgt_w_latent, tgt_h_latent = (long_out, short_out) if long_is_width else (short_out, long_out)
    eff_scale_x = tgt_w_latent / cur_w_latent if cur_w_latent else scale_by
    eff_scale_y = tgt_h_latent / cur_h_latent if cur_h_latent else scale_by
    return tgt_h_latent, tgt_w_latent, eff_scale_x, eff_scale_y


def _rebuild_keyframe_conditioning_for_stage2(
        positive, vae, chunk_first, chunk_last,
        tgt_w_latent, tgt_h_latent, frame_count, guide_frames=None):
    if chunk_first is None and chunk_last is None and not guide_frames:
        return positive
    frame_count = int(frame_count)
    if frame_count < 1:
        raise ValueError(f"Invalid Stage 2 keyframe frame_count: {frame_count}")
    tgt_w_px = int(tgt_w_latent) * 16
    tgt_h_px = int(tgt_h_latent) * 16
    new_keyframes = []
    if chunk_first is not None:
        img = _resize(chunk_first[:1], tgt_w_px, tgt_h_px, "disabled")
        new_keyframes.append({"resolved_frame_index": 0, "latent": vae.encode(img)})
    for guide in (guide_frames or []):
        image = guide.get("image")
        if image is None:
            continue
        img = _resize(image[:1], tgt_w_px, tgt_h_px, "center")
        new_keyframes.append({"resolved_frame_index": int(guide["frame_idx"]), "latent": vae.encode(img)})

    return node_helpers.conditioning_set_values(
        positive, {"minimax_keyframes": new_keyframes, "minimax_frame_count": frame_count}
    )


def _latent_resize_ref_block(blk, tgt_w_latent, tgt_h_latent):
    old_samples = blk["latent"]["samples"] if isinstance(blk["latent"], dict) else blk["latent"]
    is_video = old_samples.dim() == 5
    if is_video:
        b, c, t, h, w = old_samples.shape
        flat = old_samples.movedim(2, 1).reshape(b * t, c, h, w)
        flat = comfy.utils.common_upscale(flat, int(tgt_w_latent), int(tgt_h_latent), "bicubic", "disabled")
        new_samples = flat.reshape(b, t, c, int(tgt_h_latent), int(tgt_w_latent)).movedim(1, 2)
    else:
        new_samples = comfy.utils.common_upscale(
            old_samples, int(tgt_w_latent), int(tgt_h_latent), "bicubic", "disabled")
    new_blk = dict(blk)
    new_blk["latent"] = {"samples": new_samples} if isinstance(blk["latent"], dict) else new_samples
    new_blk["latent_h"] = int(tgt_h_latent)
    new_blk["latent_w"] = int(tgt_w_latent)
    return new_blk


def _rebuild_refs_conditioning_for_stage2(
        positive, vae, tgt_w_latent, tgt_h_latent, ref_image_size="match",
        chunk_ref_images=None, chunk_ref_videos=None):
    existing_refs = positive[0][1].get("minimax_refs") if positive else None
    if not existing_refs:
        return positive

    orig_images = list((chunk_ref_images or {}).values())
    tgt_w_px, tgt_h_px = int(tgt_w_latent) * 16, int(tgt_h_latent) * 16
    img_cursor = 0
    fresh_count, fallback_count = 0, 0
    new_refs = []
    for blk in existing_refs:
        if blk.get("kind") != "image":
            new_refs.append(blk)
            continue
        src = orig_images[img_cursor] if img_cursor < len(orig_images) else None
        img_cursor += 1
        if src is None:
            new_refs.append(_latent_resize_ref_block(blk, tgt_w_latent, tgt_h_latent))
            fallback_count += 1
            continue
        h, w = src.shape[1], src.shape[2]
        if ref_image_size == "match":
            scale = min(1.0, math.sqrt((tgt_w_px * tgt_h_px) / (w * h)))
        else:
            scale = min(1.0, REF_IMAGE_SHORT_EDGE / min(w, h))
        tw = max(CANVAS_MULTIPLE, round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        th = max(CANVAS_MULTIPLE, round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        resized = _resize(src[:1], tw, th, "disabled")
        z = vae.encode(resized)
        new_blk = dict(blk)
        new_blk["latent_h"], new_blk["latent_w"], new_blk["latent"] = th // 16, tw // 16, z
        new_refs.append(new_blk)
        fresh_count += 1

    if fresh_count:
        log.info("[MuseMinimaxDirector] Stage 2: freshly re-encoded %d Stage-2 visual "
                  "reference(s) from source pixels.", fresh_count)
    if fallback_count:
        log.info("[MuseMinimaxDirector] Stage 2: scaled %d existing reference latent(s) "
                  "as legacy fallback (no original source pixels in scope).", fallback_count)

    return node_helpers.conditioning_set_values(positive, {"minimax_refs": new_refs})


def _video_only_carry_inject(latent, source_video_samples, carry_n: int):
    import comfy.nested_tensor
    parts = latent["samples"].unbind()
    target_video, target_audio = parts[0], parts[1]
    if target_video.ndim == 4:
        target_video = target_video.unsqueeze(0)
    video_steps = 2 + 5 * ((int(carry_n) - 5) // 17)
    out_video = target_video.clone()
    out_video[:, :, :video_steps] = source_video_samples[:, :, -video_steps:].to(
        device=out_video.device, dtype=out_video.dtype)
    video_mask = torch.ones(
        (1, 1, int(out_video.shape[2]), int(out_video.shape[3]), int(out_video.shape[4])),
        device=out_video.device, dtype=torch.float32,
    )
    video_mask[:, :, :video_steps] = 0.0
    audio_mask = torch.ones(
        (1, 1, int(target_audio.shape[2]), int(target_audio.shape[3])),
        device=target_audio.device, dtype=torch.float32,
    )
    out = latent.copy()
    out["samples"] = comfy.nested_tensor.NestedTensor((out_video, target_audio))
    out["noise_mask"] = comfy.nested_tensor.NestedTensor((video_mask, audio_mask))
    return out, int(carry_n)


class MuseMinimaxDirector:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": ([MODE_REFERENCE, MODE_FIRST_LAST, MODE_HYBRID], {"default": MODE_REFERENCE}),
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "audio_vae": ("VAE", {"tooltip": "Needed for final audio decode in both modes — H3 always builds a joint audio+video latent internally, even in First/Last Frame mode."}),
                "aspect_ratio": (ASPECT_RATIO_OPTIONS, {"default": AspectRatio.WIDESCREEN_H.value}),
                "megapixels": ("FLOAT", {"default": 0.5, "min": 0.2, "max": 2.0, "step": 0.01}),
                "multiple": ("INT", {"default": 32, "min": 8, "max": 128, "step": 8, "advanced": True}),
                "resize_method": (["original", "crop", "pad", "stretch"], {"default": "original", "tooltip":
                    "How every character/background reference image and First/Last Frame image gets fit to "
                    "the output resolution when its own aspect ratio doesn't match. 'crop' scales up and "
                    "center-crops the excess (no distortion, may crop the edges of a person/scene). 'pad' "
                    "scales down to fit entirely within the frame and adds black bars (nothing cropped, but "
                    "the bars become visible reference content). 'stretch' resizes directly, distorting "
                    "proportions."}),
                "duration_seconds": ("FLOAT", {"default": 15.0, "min": 1.0, "max": 900.0, "step": 0.5,
                    "tooltip": "Total length of the finished video. Automatically split into multiple H3 "
                               "generation calls if longer than chunk_duration_seconds, stitched together."}),
                "chunk_duration_seconds": ("FLOAT", {"default": 15.0, "min": 3.0, "max": 15.0, "step": 0.5,
                    "tooltip": "Length of each individual H3 call. H3's own trained range tops out around "
                               "15s per call — longer totals get split into chunks this long (the final "
                               "chunk absorbs whatever's left over, so it may be shorter). Reference mode: "
                               "each continuation chunk is fed the previous chunk's own last few frames "
                               "and last few seconds of audio as reference video/audio, plus an explicit "
                               "instruction to continue seamlessly rather than cut. First/Last Frame mode: "
                               "continuation falls back to the previous chunk's last frame only."}),
                "ref_image_size": (["match", "max"], {
                    "default": "max",
                    "tooltip": "'match' scales references down to the generation's pixel area (faster). "
                               "'max' keeps up to a 2048px short edge for stronger identity fidelity, but "
                               "reference tokens ride every sampling step so it's several times slower. "
                               "Reference (Omni) mode only.",
                }),
                "hybrid_continuation": ("BOOLEAN", {"default": False, "tooltip":
                    "Reference (Omni) mode only, needs model_fl2va connected. Reference mode's own "
                    "carry-over (ref_video/ref_audio) is a soft reference, not a hard lock — H3 can still "
                    "cut to a new composition at a chunk boundary despite it. When this is on, continuation "
                    "chunks (2nd onward) switch to a hard-locked first-frame anchor instead: the exact last "
                    "frame of the previous chunk, via the separate First/Last-Frame checkpoint's real "
                    "keyframe-lock mechanism. The first chunk always runs Reference (Omni) normally, so "
                    "character/background images still establish identity — continuation chunks just don't "
                    "get fresh reference-image reinforcement after that (the anchor frame itself already "
                    "carries the correct likeness forward, since it's real output from the reference-anchored "
                    "first chunk, not a blank start)."}),
                "seam_interpolation_frames": ("INT", {"default": 2, "min": 0, "max": 8, "step": 1, "tooltip":
                    "Reference (Omni) mode only, 2+ chunks. Two chunks are independent generation calls, so "
                    "even with a working continuation anchor, the camera position can drift a few pixels "
                    "right at the seam. Replaces the next chunk's first N real frames with N real "
                    "in-between frames computed via RIFE optical-flow interpolation (requires "
                    "ComfyUI-Frame-Interpolation) from the two actual boundary frames, rather than a naive "
                    "cross-dissolve — a plain alpha blend doesn't know the camera moved and ghosts instead "
                    "of smoothing. Replaces rather than inserts so total output length never changes and "
                    "audio can never drift out of sync with it. 0 disables it (hard cut)."}),
                "vae_reencode_carry_test": ("BOOLEAN", {"default": True, "tooltip":
                    "Any mode, 2+ chunks (same scope as the plain anchor mechanism it replaces). Proven "
                    "out and confirmed working (2026-09-03) — on by default now, a real option, not a "
                    "test/experimental one. "
                    "Replaces the plain first-frame-anchor continuity (_KEYFRAME_INJECTION_FRAMES discard) "
                    "with LTX Director's own mechanism: the "
                    "previous chunk's actual final vae_reencode_carry_length frames of decoded output "
                    "(+ matching audio) are freshly VAE re-encoded (not the sampler's own raw latent tail) "
                    "and hard-frozen (noise-masked) as this chunk's own opening latent prefix, via "
                    "MiniMaxH3GeneratedAVMaskedContext (ComfyUI-H3-Motion-Context-MultiRef) — the same "
                    "extend-then-trim shape as the plain anchor path, just a different, ground-truth-pixel "
                    "source for the carried prefix. Works with two_stage_sampling on or off: with it off, "
                    "injects once, before the single sampling pass; with it on, injects TWICE — once before "
                    "Stage 1 (so the early, composition-deciding steps are actually anchored) and again after "
                    "the Stage-2 upscale, right before the real final pass (since the upscale's own priming "
                    "step forces the mask back to unprotected regardless of the first injection). Confirmed "
                    "the Stage-1 injection alone isn't optional: skipping it let a real two-stage render "
                    "invent an entirely different shot at the cut. When off, behaves exactly as before."}),
                "vae_reencode_carry_length": ("INT", {"default": 39, "min": 22, "max": 90, "step": 1, "tooltip":
                    "Only used when vae_reencode_carry_test is on. Requested carry window in pixel frames — "
                    "snapped internally to H3's own valid video-VAE / audio-clock grid (39 is both a valid "
                    "H3 run and the shared audio boundary, matching MiniMaxH3GeneratedAVMaskedContext's own "
                    "default)."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff}),
                "seed_hunt": ("BOOLEAN", {"default": False, "tooltip":
                    "When on, runs 4 full passes total — identical settings, only the seed differs — and "
                    "fills the candidate_1..4 outputs (candidate_1 is always the main seed; 2-4 use seed + "
                    "N*1,000,003). Wire candidate_1..4_images/audio into MuseMinimaxRefine to pick one and "
                    "refine it at higher resolution. Takes ~4x as long as a single run — set megapixels low "
                    "here for cheap scouting, then refine at full resolution downstream."}),
                "use_prompt_override": ("BOOLEAN", {"default": True, "tooltip":
                    "When on, every chunk's prompt is replaced with whatever's wired into prompt_override — "
                    "the timeline's characters/CUTs/soundscape are ignored for prompt purposes (reference "
                    "images, sampling, and chunking still work normally). For someone who already has a "
                    "fully-formatted H3 prompt and wants to skip the Director's own compiler entirely, same "
                    "as typing directly into the stock node's prompt box. For a multi-chunk render, split "
                    "prompt_override into one section per chunk with a '--- Chunk N/M ---' header line "
                    "(same format this node's own compiled_prompt output uses) — each chunk then gets only "
                    "its own section; with no such headers, the whole string is used as-is for every chunk, "
                    "same as before this per-chunk splitting existed."}),
                "steps": ("INT", {"default": 10, "min": 1, "max": 100}),
                "sampler_name": (list(comfy.samplers.KSampler.SAMPLERS), {"default": "euler"}),
                "scheduler": (list(dict.fromkeys(
                    ["simple", "normal", "beta", "sgm_uniform"]
                    + list(comfy.samplers.KSampler.SCHEDULERS)
                )), {"default": "beta"}),
                "two_stage_sampling": ("BOOLEAN", {"default": True, "tooltip":
                    "On by default. Runs the first few steps at a lower resolution, upscales the "
                    "video latent directly (no VAE round-trip), then finishes the remaining steps "
                    "at full resolution on the same continuous noise schedule. Off keeps the older "
                    "single-pass behavior."}),
                "two_stage_first_pass_steps": ("INT", {"default": 6, "min": 1, "max": 50, "step": 1, "tooltip":
                    "How many of the total steps run at the lower resolution before the upscale. "
                    "6 is the confirmed shipped default (2026-09-03). Cap raised from 6 to 50 "
                    "(2026-09-02) so higher Stage-1 step counts (another public H3 workflow uses "
                    "8-15) can actually be tested — clamped internally to steps-1 either way, so "
                    "setting this above your own 'steps' total just uses everything up to the last "
                    "step, not an error."}),
                "two_stage_latent_upscale_model": (_scan_latent_upscale_models(), {"tooltip":
                    "Which trained latent-upscale checkpoint to use (from "
                    "ComfyUI/models/latent_upscale_models/). Real learned network, not interpolation."}),
                "two_stage_target_megapixels": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 2.0, "step": 0.01, "tooltip":
                    "Target resolution for the Stage-2 upscale, in megapixels. Aspect ratio is preserved "
                    "and the result is aligned to MiniMax H3's 32-pixel canvas grid."}),
                "two_stage_seed_hunt_latent_only": ("BOOLEAN", {"default": False, "tooltip":
                    "For scouting with Seed Hunt: stops each pass after Stage 1 instead of also running "
                    "the expensive Stage 2 upscale for all 4 candidates. images/audio become a cheap "
                    "low-res preview of Stage 1 only; the real, continuable Stage 1 latent is exposed on "
                    "the candidate_N_latent outputs — wire those into Muse Minimax Refine V1.2, pick your "
                    "favorite there, and only that one pays the Stage 2 cost."}),
                "shift_video": ("FLOAT", {"default": 12.0, "min": 0.0, "max": 100.0, "step": 1.0, "advanced": True}),
                "shift_audio": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 100.0, "step": 1.0, "advanced": True}),
                "timeline_data": ("STRING", {"default": "{}", "multiline": False}),
                "enable_seed_hunt": ("BOOLEAN", {"default": False, "tooltip":
                    "Off: exactly one normal run, full stop — candidate_count below is ignored. "
                    "On: runs a Seed Hunt scouting session using candidate_count candidates."}),
                "candidate_count": (["1", "2", "3", "4"], {"default": "1", "tooltip":
                    "Only used when Enable Seed Hunt (above) is on. How many candidates to scout — "
                    "always candidates 1 through N in sequence (never a gap), seed + N*1,000,003 per "
                    "extra pass — filling that many candidate_N outputs. Each extra candidate is one "
                    "more full pass, so 4 takes ~4x as long as 1; set megapixels low here for cheap "
                    "scouting, then refine your favorite at full resolution downstream."}),
                "vae_reencode_carry_video_only_test": ("BOOLEAN", {"default": False, "tooltip":
                    "Only used when vae_reencode_carry_test is also on. Proven out and confirmed working "
                    "(2026-09-03) — a real option, not a test/diagnostic-only one. Use it when you want the "
                    "proven video-continuity splice across a chunk boundary WITHOUT carrying the previous "
                    "chunk's audio into the next one — same video-prefix/video-mask math, same carry_n/"
                    "alignment, same post-generation trim as vae_reencode_carry_test's own video half. The "
                    "difference: chunk 2's own audio latent and its noise mask are left completely untouched "
                    "(H3 generates that audio fully fresh, no continuity anchor) instead of going through "
                    "MiniMaxH3GeneratedAVMaskedContext's own audio re-encode+splice. Originally built to "
                    "isolate a reported audio-degradation symptom from the video carry — turning this on "
                    "confirmed the audio re-encode/splice as the cause, so it's also the right toggle whenever "
                    "you specifically want fresh audio per chunk with continuous video."}),
                "long_form_enabled": ("BOOLEAN", {"default": False, "tooltip":
                    "Lip Sync only. Saves a named project, completed chunks, and the latest continuation checkpoint to persistent disk storage."}),
                "long_form_project_id": ("STRING", {"default": "", "multiline": False}),
                "render_chunk_start": ("INT", {"default": 1, "min": 1, "max": 999, "step": 1}),
                "render_chunk_end": ("INT", {"default": 999, "min": 1, "max": 999, "step": 1}),
                "two_stage_enable_temporal_chunking": ("BOOLEAN", {"default": False, "tooltip":
                    "Only used when two_stage_sampling is on. The Stage-2 latent upscaler "
                    "(MinimaxH3LatentUpscaler3D) internally splits long chunks into overlapping "
                    "temporal pieces and blends them, rather than upscaling the whole chunk as one "
                    "piece. Off (default, confirmed 2026-09-03) upscales the whole chunk in one "
                    "piece — slower/more VRAM, but skips the internal overlap-blend. On splits into "
                    "overlapping temporal pieces instead — this node's older always-on behavior."}),
                # Ported from the Beta Director's own raw_latent_carry_test (2026-09-02) —
                # appended here, at the true end of "required", same positional-restore
                # reasoning as every other widget added after this node shipped. Now
                # confirmed working (2026-09-03) and, along with vae_reencode_carry_test,
                # defaults to on for every fresh node going forward — this only affects
                # newly-created node instances; an existing saved workflow keeps whatever
                # value it already has stored, this default never overrides that.
                "raw_latent_carry_test": ("BOOLEAN", {"default": True, "tooltip":
                    "Any mode, 2+ chunks. Proven out and confirmed working (2026-09-03) — on by default "
                    "now, a real option, not an experimental one. Takes priority over vae_reencode_carry_test "
                    "when both are on (mutually exclusive per chunk, not stacked). Copies the "
                    "previous chunk's own raw final sampled AV latent straight into this chunk's "
                    "opening vae_reencode_carry_length frames and hard-freezes them via "
                    "MiniMaxH3GeneratedAVMaskedContext — no VAE decode/re-encode round trip for "
                    "that carried window, unlike vae_reencode_carry_test. Ported from the Beta "
                    "Director, where it was confirmed to hold room/prop geometry across a cut "
                    "better than conditioning-only approaches. No guarantee content past the "
                    "carried window won't still drift — this only makes the boundary itself a "
                    "hard constraint instead of a soft one."}),
            },
            "optional": {
                "model_fl2va": ("MODEL", {"tooltip": "The separate First/Last-Frame checkpoint (not the same "
                    "weights as the main Reference/Omni model input) — load it via its own loader. Used whenever "
                    "a First/Last-Frame-style generation actually happens: First/Last Frame mode itself, and "
                    "Hybrid Continuation's chunk-to-chunk lock while in Reference mode. If left unconnected, "
                    "First/Last Frame mode falls back to the main model input instead — which should normally "
                    "hold the Reference/ref2va checkpoint, not this one, so results may be degraded."}),
                "prompt_override": ("STRING", {"forceInput": True, "tooltip":
                    "Wire in any plain text node (e.g. a Text Multiline node) with an already-formatted H3 "
                    "prompt. Only takes effect when use_prompt_override is on."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING", "IMAGE",
                     "IMAGE", "AUDIO", "IMAGE", "AUDIO", "IMAGE", "AUDIO", "IMAGE", "AUDIO",
                     "LATENT", "LATENT", "LATENT", "LATENT",
                     "AUDIO", "AUDIO", "AUDIO")
    RETURN_NAMES = ("images", "audio", "compiled_prompt", "ref_images_used",
                     "candidate_1_images", "candidate_1_audio", "candidate_2_images", "candidate_2_audio",
                     "candidate_3_images", "candidate_3_audio", "candidate_4_images", "candidate_4_audio",
                     "candidate_1_latent", "candidate_2_latent", "candidate_3_latent", "candidate_4_latent",
                     "ref_audio_1_used", "ref_audio_2_used", "ref_audio_3_used")
    FUNCTION = "execute"
    CATEGORY = "Muse Collective"

    def execute(self, mode, model, clip, vae, audio_vae, aspect_ratio, megapixels, multiple, resize_method,
                duration_seconds, chunk_duration_seconds, ref_image_size, hybrid_continuation, seam_interpolation_frames,
                vae_reencode_carry_test, vae_reencode_carry_length,
                seed, seed_hunt, use_prompt_override, steps, sampler_name, scheduler,
                two_stage_sampling, two_stage_first_pass_steps, two_stage_latent_upscale_model,
                two_stage_target_megapixels, two_stage_seed_hunt_latent_only, shift_video, shift_audio,
                timeline_data, enable_seed_hunt=False, candidate_count="1",
                vae_reencode_carry_video_only_test=False,
                long_form_enabled=False, long_form_project_id="", render_chunk_start=1, render_chunk_end=999,
                two_stage_enable_temporal_chunking=False, raw_latent_carry_test=True,
                model_fl2va=None, prompt_override=None):
        tdata = _parse_timeline(timeline_data)
        width, height = _resolve_resolution(aspect_ratio, megapixels, multiple)
        shared_tdata = tdata
        if mode == MODE_HYBRID:
            shared_tdata = dict(tdata)
            shared_tdata["characters"] = [
                entry for entry in (tdata.get("characters") or [])
                if entry and entry.get("shared")
            ]
        char_ref_images, subject_lines, subject_retention_meta, subject_number_by_char_index = _build_character_subjects(
            shared_tdata, width, height, resize_method)
        subject_count = len(subject_lines)
        dialogue_language = (tdata.get("dialogue_language") or "English").strip() or "English"
        locations = [
            entry for entry in (tdata.get("locations") or [])
            if mode != MODE_HYBRID or (entry and entry.get("shared"))
        ]
        guide_entries = []
        first_frame = None
        last_frame = None
        if mode in (MODE_FIRST_LAST, MODE_HYBRID):
            first_frame_entry = tdata.get("firstFrameImage") or {}
            last_frame_entry = tdata.get("lastFrameImage") or {}
            first_frame = _fit_image_to_target(_load_character_image(first_frame_entry) if first_frame_entry else None, width, height, resize_method)
            last_frame = _fit_image_to_target(_load_character_image(last_frame_entry) if last_frame_entry else None, width, height, resize_method)
        bg_index = len(char_ref_images)

        ref_images_used_list = []
        if mode in (MODE_REFERENCE, MODE_HYBRID):
            ref_images_used_list.extend(char_ref_images.values())
            chunk1_location = _resolve_location_for_chunk(locations, 1)
            if chunk1_location:
                loc_tensor = _load_character_image(chunk1_location)
                if loc_tensor is not None:
                    loc_tensor = _fit_reference_image(loc_tensor, width, height, chunk1_location.get("fit", "original"))
                    ref_images_used_list.append(loc_tensor)
        ref_images_used = torch.cat(
            [_fit_image_to_target(t, width, height, "pad") for t in ref_images_used_list], dim=0
        ) if ref_images_used_list else torch.zeros((0, height, width, 3))

        buckets, chunk_lengths, chunk_bounds = _bucket_segments_into_chunks(tdata, duration_seconds, chunk_duration_seconds)
        num_chunks = len(buckets)
        long_form_enabled = bool(long_form_enabled)
        render_start_idx = max(0, min(num_chunks - 1, int(render_chunk_start) - 1))
        render_end_idx = max(render_start_idx, min(num_chunks - 1, int(render_chunk_end) - 1))
        all_audio_entries = list(tdata.get("refAudios") or [])
        for _chunk in (tdata.get("chunks") or []):
            all_audio_entries.extend(_chunk.get("localRefAudios") or [])
        has_lip_sync = any(
            entry and entry.get("file") and (entry.get("retention") or "reference") == "fully_copy"
            for entry in all_audio_entries
        )
        if long_form_enabled:
            if mode not in (MODE_REFERENCE, MODE_HYBRID) or not has_lip_sync:
                raise ValueError("Long-Form Resume is available only for Reference/Hybrid Lip Sync renders.")
            if enable_seed_hunt:
                raise ValueError("Long-Form Resume cannot be combined with Seed Hunt.")
            _read_project(long_form_project_id)
        else:
            render_start_idx, render_end_idx = 0, num_chunks - 1
        candidate_total = max(1, min(4, int(candidate_count))) if enable_seed_hunt else 1

        log.info(
            "[MuseMinimaxDirector] mode=%s, %dx%d, seed=%d, seed_hunt=%s, candidates=%d, %d chunk(s): %s (total %.1fs)",
            mode, width, height, seed, enable_seed_hunt, candidate_total, num_chunks,
            ", ".join(f"~{c:.1f}s" for c in chunk_lengths), sum(chunk_lengths),
        )

        from nodes import NODE_CLASS_MAPPINGS
        RandomNoise = NODE_CLASS_MAPPINGS["RandomNoise"]
        BasicGuider = NODE_CLASS_MAPPINGS["BasicGuider"]
        KSamplerSelect = NODE_CLASS_MAPPINGS["KSamplerSelect"]
        BasicScheduler = NODE_CLASS_MAPPINGS["BasicScheduler"]
        SamplerCustomAdvanced = NODE_CLASS_MAPPINGS["SamplerCustomAdvanced"]
        VAEDecode = NODE_CLASS_MAPPINGS["VAEDecode"]
        VAEDecodeAudio = NODE_CLASS_MAPPINGS["VAEDecodeAudio"]
        SplitSigmas = NODE_CLASS_MAPPINGS["SplitSigmas"] if two_stage_sampling else None
        DisableNoise = NODE_CLASS_MAPPINGS["DisableNoise"] if two_stage_sampling else None
        LTXVSeparateAVLatent = NODE_CLASS_MAPPINGS["LTXVSeparateAVLatent"] if two_stage_sampling else None
        LTXVConcatAVLatent = NODE_CLASS_MAPPINGS["LTXVConcatAVLatent"] if two_stage_sampling else None
        MinimaxH3LatentUpscaler3D = None
        if two_stage_sampling:
            MinimaxH3LatentUpscaler3D = NODE_CLASS_MAPPINGS.get("MinimaxH3LatentUpscaler3D")
            if MinimaxH3LatentUpscaler3D is None:
                raise RuntimeError(
                    "two_stage_sampling is on but 'MinimaxH3LatentUpscaler3D' isn't registered — "
                    "install Comfyui_Minimax_h3_latent_Upscaler into custom_nodes."
                )
            if not two_stage_latent_upscale_model or str(two_stage_latent_upscale_model).startswith("("):
                raise RuntimeError(
                    "two_stage_sampling is on but no trained latent-upscale model is selected — "
                    "place a checkpoint in ComfyUI/models/latent_upscale_models/."
                )
        RIFE_VFI = NODE_CLASS_MAPPINGS.get("RIFE VFI")
        MiniMaxH3SongMaskedAVContext = NODE_CLASS_MAPPINGS.get("MiniMaxH3SongMaskedAVContext")
        VAEEncode = NODE_CLASS_MAPPINGS["VAEEncode"]
        VAEEncodeAudio = None
        MiniMaxH3GeneratedAVMaskedContext = None
        if vae_reencode_carry_test:
            VAEEncodeAudio = NODE_CLASS_MAPPINGS.get("VAEEncodeAudio")
            if VAEEncodeAudio is None:
                raise RuntimeError("vae_reencode_carry_test is on but the stock 'VAEEncodeAudio' node "
                                    "isn't registered — check this ComfyUI install is up to date.")
            MiniMaxH3GeneratedAVMaskedContext = NODE_CLASS_MAPPINGS.get("MiniMaxH3GeneratedAVMaskedContext")
            if MiniMaxH3GeneratedAVMaskedContext is None:
                raise RuntimeError("vae_reencode_carry_test is on but 'MiniMaxH3GeneratedAVMaskedContext' "
                                    "isn't registered — install ComfyUI-H3-Motion-Context-MultiRef into "
                                    "custom_nodes.")

        shifted_model = _unpack_node_result(_execute_comfy_node(
            MiniMaxH3SigmaShift, model=model, shift_video=shift_video, shift_audio=shift_audio,
        ))[0]
        shifted_model_fl2va = None
        if model_fl2va is not None:
            shifted_model_fl2va = _unpack_node_result(_execute_comfy_node(
                MiniMaxH3SigmaShift, model=model_fl2va, shift_video=shift_video, shift_audio=shift_audio,
            ))[0]
        use_hybrid = mode == MODE_REFERENCE and hybrid_continuation and model_fl2va is not None
        if mode == MODE_REFERENCE and hybrid_continuation and model_fl2va is None:
            log.warning("[MuseMinimaxDirector] hybrid_continuation is on but model_fl2va isn't connected — "
                        "falling back to normal Reference (Omni) continuity for every chunk.")
        elif mode in (MODE_FIRST_LAST, MODE_HYBRID) and model_fl2va is None:
            log.warning("[MuseMinimaxDirector] First/Last Frame mode has no model_fl2va connected — falling "
                        "back to the main model input, which should normally hold the Reference/ref2va "
                        "checkpoint, not the First/Last-Frame one. Results may be degraded; wire the fl2va "
                        "checkpoint into model_fl2va for correct output.")
        sampler = _unpack_node_result(_execute_comfy_node(KSamplerSelect, sampler_name=sampler_name))[0]

        user_ref_videos = []
        for ui_idx, entry in enumerate((tdata.get("refVideos") or [])[:3]):
            if not entry or not entry.get("file"):
                continue
            if mode == MODE_HYBRID and not entry.get("shared"):
                continue
            tensor = _load_ref_video_tensor(entry)
            if tensor is None:
                continue
            paired_audio = _load_ref_audio_clip(entry) if entry.get("includeAudio") else None
            user_ref_videos.append((tensor, paired_audio, entry, ui_idx))

        user_ref_audios = []
        for ui_idx, entry in enumerate((tdata.get("refAudios") or [])[:3]):
            if not entry or not entry.get("file"):
                continue
            if mode == MODE_HYBRID and not entry.get("shared"):
                continue
            clip_audio = _load_ref_audio_clip(entry)
            if clip_audio is not None:
                user_ref_audios.append((clip_audio, entry, ui_idx))

        ref_audio_by_idx = {ui_idx: clip_audio for clip_audio, _entry, ui_idx in user_ref_audios}
        ref_audio_1_used = ref_audio_by_idx.get(0)
        ref_audio_2_used = ref_audio_by_idx.get(1)
        ref_audio_3_used = ref_audio_by_idx.get(2)

        run_scout_dir = tempfile.mkdtemp(prefix="muse_v1_4_scout_") if two_stage_seed_hunt_latent_only else None

        def _run_pass(pass_seed, candidate_idx=0):
            all_images = []
            all_waveform = None
            audio_sample_rate = None
            compiled_prompts = []
            prev_chunk_images = None
            prev_chunk_audio = None
            prev_lip_sync_final_latent = None
            prev_lip_sync_grid_overrun = 0
            # raw_latent_carry_test's own state — ported from the Beta Director,
            # see that toggle's own tooltip for the full reasoning. Tracked
            # separately from prev_chunk_images/_audio (which vae_reencode_carry_test
            # uses): these hold the actual un-decoded sampler latents, matched by
            # resolution (Stage 1 to Stage 1, final to final) so no cross-resolution
            # resize is ever needed at the injection point itself.
            prev_chunk_stage1_context_latent = None
            prev_chunk_final_context_latent = None
            if long_form_enabled and render_start_idx > 0:
                checkpoint = _load_long_form_checkpoint(long_form_project_id)
                if int(checkpoint.get("completed_chunk") or 0) != render_start_idx:
                    raise ValueError(
                        f"Resume checkpoint ends at chunk {checkpoint.get('completed_chunk', 0)}, "
                        f"so the next render must start at chunk {int(checkpoint.get('completed_chunk') or 0) + 1}."
                    )
                saved_meta = checkpoint.get("metadata") or {}
                if int(saved_meta.get("width", width)) != width or int(saved_meta.get("height", height)) != height:
                    raise ValueError("Project resolution changed since its checkpoint; restore the saved project settings before resuming.")
                if int(saved_meta.get("seed", pass_seed)) != int(pass_seed):
                    raise ValueError("Project seed changed since its checkpoint; restore the saved project settings before resuming.")
                prev_chunk_images = checkpoint["tail_frames"].float()
                prev_lip_sync_final_latent = _latent_from_saved_parts(checkpoint["latent_parts"])
                prev_lip_sync_grid_overrun = int(checkpoint.get("grid_overrun") or 0)
                log.info("[MuseMinimaxDirector] Resuming long-form project %s at chunk %d from disk checkpoint.", long_form_project_id, render_start_idx + 1)
            last_chunk_stage1_latent = None
            last_chunk_first = None
            last_chunk_last = None
            last_chunk_frame_count = None
            last_chunk_shifted_model = None

            for chunk_idx in range(render_start_idx, render_end_idx + 1):
                chunk_segments = buckets[chunk_idx]
                chunk_len_seconds = chunk_lengths[chunk_idx]
                visible_chunk_length = align_frame_count(max(5, round(chunk_len_seconds * 24)))
                continuation_extension = 0
                if chunk_idx > 0 and prev_chunk_images is not None:
                    carry_estimate = int(vae_reencode_carry_length) if vae_reencode_carry_test else _KEYFRAME_INJECTION_FRAMES
                    continuation_extension = (
                        align_frame_count(visible_chunk_length + carry_estimate)
                        - visible_chunk_length
                    )
                chunk_length = visible_chunk_length + continuation_extension
                is_last_chunk = chunk_idx == num_chunks - 1
                chunk_start_sec = chunk_bounds[chunk_idx][0]

                saved_chunks_for_pg = tdata.get("chunks") or []
                this_chunk_data = saved_chunks_for_pg[chunk_idx] if chunk_idx < len(saved_chunks_for_pg) else {}
                chunk_generation_mode = mode
                if mode == MODE_HYBRID:
                    selected_chunk_mode = (this_chunk_data.get("generation_mode") or "Hybrid").strip()
                    chunk_generation_mode = {
                        "Reference": MODE_REFERENCE,
                        "First/Last Frame": MODE_FIRST_LAST,
                        "Hybrid": MODE_FIRST_LAST,
                    }.get(selected_chunk_mode, MODE_REFERENCE)

                chunk_tdata = tdata
                chunk_user_ref_videos = list(user_ref_videos)
                if any(entry.get("continueAcrossChunks") for _t, _p, entry, _idx in user_ref_videos):
                    rebuilt_ref_videos = []
                    for tensor, paired_audio, entry, ui_idx in user_ref_videos:
                        if not entry.get("continueAcrossChunks"):
                            rebuilt_ref_videos.append((tensor, paired_audio, entry, ui_idx))
                            continue
                        base_start = float(entry.get("trimStartSec", 0) or 0)
                        base_end = entry.get("trimEndSec")
                        slice_start = base_start + chunk_start_sec
                        slice_end = slice_start + chunk_len_seconds
                        if base_end is not None:
                            slice_end = min(slice_end, float(base_end))
                        if slice_start >= slice_end:
                            log.warning("[MuseMinimaxDirector] chunk %d starts at %.2fs, past the end of this "
                                        "video's own Set In/Out window (%.2fs-%s) — reusing its final slice "
                                        "instead of an empty one.", chunk_idx + 1, chunk_start_sec, base_start, base_end)
                            rebuilt_ref_videos.append((tensor, paired_audio, entry, ui_idx))
                            continue
                        chunk_entry = dict(entry)
                        chunk_entry["trimStartSec"] = slice_start
                        chunk_entry["trimEndSec"] = slice_end
                        chunk_tensor = _load_ref_video_tensor(chunk_entry)
                        if chunk_tensor is None:
                            rebuilt_ref_videos.append((tensor, paired_audio, entry, ui_idx))
                            continue
                        chunk_paired_audio = _load_ref_audio_clip(chunk_entry) if entry.get("includeAudio") else None
                        rebuilt_ref_videos.append((chunk_tensor, chunk_paired_audio, chunk_entry, ui_idx))
                    chunk_user_ref_videos = rebuilt_ref_videos
                chunk_user_ref_audios = list(user_ref_audios)
                if mode == MODE_HYBRID:
                    shared_characters = tdata.get("characters") or []
                    local_characters = this_chunk_data.get("localCharacters") or []
                    effective_characters = []
                    for slot_idx in range(MAX_CHARACTER_SLOTS):
                        shared_entry = shared_characters[slot_idx] if slot_idx < len(shared_characters) else None
                        local_entry = local_characters[slot_idx] if slot_idx < len(local_characters) else None
                        if shared_entry and shared_entry.get("shared") and (shared_entry.get("file") or shared_entry.get("image_b64")):
                            effective_characters.append(shared_entry)
                        else:
                            effective_characters.append(local_entry)
                    chunk_tdata = dict(tdata)
                    chunk_tdata["characters"] = effective_characters

                    shared_video_by_slot = {ui_idx: (tensor, paired, meta, ui_idx) for tensor, paired, meta, ui_idx in user_ref_videos}
                    chunk_user_ref_videos = []
                    local_videos = this_chunk_data.get("localRefVideos") or []
                    for slot_idx in range(3):
                        if slot_idx in shared_video_by_slot:
                            chunk_user_ref_videos.append(shared_video_by_slot[slot_idx])
                            continue
                        entry = local_videos[slot_idx] if slot_idx < len(local_videos) else None
                        if not entry or not entry.get("file"):
                            continue
                        tensor = _load_ref_video_tensor(entry)
                        if tensor is not None:
                            paired = _load_ref_audio_clip(entry) if entry.get("includeAudio") else None
                            chunk_user_ref_videos.append((tensor, paired, entry, slot_idx))

                    shared_audio_by_slot = {ui_idx: (clip_audio, meta, ui_idx) for clip_audio, meta, ui_idx in user_ref_audios}
                    chunk_user_ref_audios = []
                    local_audios = this_chunk_data.get("localRefAudios") or []
                    for slot_idx in range(3):
                        if slot_idx in shared_audio_by_slot:
                            chunk_user_ref_audios.append(shared_audio_by_slot[slot_idx])
                            continue
                        entry = local_audios[slot_idx] if slot_idx < len(local_audios) else None
                        if not entry or not entry.get("file"):
                            continue
                        clip_audio = _load_ref_audio_clip(entry)
                        if clip_audio is not None:
                            chunk_user_ref_audios.append((clip_audio, entry, slot_idx))

                full_lip_sync_candidates = [
                    (clip_audio, meta, ui_idx)
                    for clip_audio, meta, ui_idx in chunk_user_ref_audios
                    if (meta.get("retention") or "reference") == "fully_copy"
                ]
                chunk_lip_sync_master_audio = (
                    full_lip_sync_candidates[0][0] if full_lip_sync_candidates else None
                )
                sliced_chunk_audios = []
                for clip_audio, meta, ui_idx in chunk_user_ref_audios:
                    if (meta.get("retention") or "reference") == "fully_copy" and meta.get("file"):
                        selected_start = float(meta.get("trimStartSec", 0) or 0)
                        selected_end_raw = meta.get("trimEndSec")
                        chunk_audio_start = selected_start + float(chunk_bounds[chunk_idx][0])
                        chunk_audio_end = selected_start + float(chunk_bounds[chunk_idx][1])
                        if selected_end_raw is not None:
                            chunk_audio_end = min(chunk_audio_end, float(selected_end_raw))
                        per_chunk_audio = _load_ref_audio_clip({
                            **meta,
                            "trimStartSec": chunk_audio_start,
                            "trimEndSec": chunk_audio_end,
                        })
                        if per_chunk_audio is not None:
                            clip_audio = per_chunk_audio
                    sliced_chunk_audios.append((clip_audio, meta, ui_idx))
                chunk_user_ref_audios = sliced_chunk_audios
                lip_sync_candidates = [
                    (clip_audio, meta, ui_idx)
                    for clip_audio, meta, ui_idx in chunk_user_ref_audios
                    if (meta.get("retention") or "reference") == "fully_copy"
                ]
                chunk_lip_sync_audio = lip_sync_candidates[0][0] if lip_sync_candidates else None
                chunk_lip_sync_meta = lip_sync_candidates[0][1] if lip_sync_candidates else None
                if len(lip_sync_candidates) > 1:
                    log.warning(
                        "[MuseMinimaxDirector] Chunk %d has %d fully_copy audio slots. "
                        "Only the first can be the complete final track; locking Ref Audio %d.",
                        chunk_idx + 1, len(lip_sync_candidates), lip_sync_candidates[0][2] + 1,
                    )
                char_ref_images, subject_lines, subject_retention_meta, subject_number_by_char_index = _build_character_subjects(
                    chunk_tdata, width, height, resize_method)
                subject_count = len(subject_lines)
                bg_index = len(char_ref_images)
                configured_first = first_frame
                configured_last = last_frame if is_last_chunk else None
                if mode == MODE_HYBRID:
                    first_entry = this_chunk_data.get("firstFrameImage") or (
                        tdata.get("firstFrameImage") if chunk_idx == 0 else {}
                    ) or {}
                    last_entry = this_chunk_data.get("lastFrameImage") or (
                        tdata.get("lastFrameImage") if is_last_chunk else {}
                    ) or {}
                    configured_first = _fit_image_to_target(
                        _load_character_image(first_entry) if first_entry else None,
                        width, height, resize_method)
                    configured_last = _fit_image_to_target(
                        _load_character_image(last_entry) if last_entry else None,
                        width, height, resize_method)

                style_line = (this_chunk_data.get("style_line") or "").strip()
                scene_anchors = [
                    (entry.get("sceneAnchor") or "").strip()
                    for _t, _p, entry, _idx in user_ref_videos
                    if (entry.get("sceneAnchor") or "").strip()
                ]
                if scene_anchors:
                    style_line = (style_line + " " if style_line else "") + " ".join(scene_anchors)

                chunk_ref_videos = None
                chunk_ref_audios = None
                chunk_ref_images = {}
                chunk_carry_trim_frames = None
                use_hybrid_chunk = use_hybrid and prev_chunk_images is not None

                base_continuity_extra = ""
                base_soundscape_note = ""
                if use_hybrid_chunk:
                    chunk_first, chunk_last = prev_chunk_images[-1:], None
                    base_continuity_extra = (
                        " Continue the ongoing action naturally from this pose and framing — "
                        "no restart, no new take."
                    )
                    has_dialogue = any('"' in (seg.get("prompt") or "") for seg in chunk_segments)
                    if not has_dialogue:
                        base_soundscape_note = (
                            "No reference audio grounds this chunk — keep the soundscape ambient and "
                            "grounded only in whatever is actually happening in the shot description, "
                            "consistent with the previous shot's environment. No invented sound effects "
                            "or actions beyond what's described, and no dialogue or vocalization unless "
                            "the shot description explicitly includes spoken lines."
                        )
                elif chunk_generation_mode != MODE_REFERENCE:
                    chunk_first = configured_first if configured_first is not None else (
                        prev_chunk_images[-1:] if prev_chunk_images is not None else None
                    )
                    chunk_last = configured_last
                    if prev_chunk_images is not None:
                        base_continuity_extra = (
                            " Continue the ongoing action naturally from this pose and framing — "
                            "no restart, no new take."
                        )
                else:
                    chunk_first = chunk_last = None

                chunk_guides = []
                if mode == MODE_HYBRID:
                    carry_prefix = 0
                    if chunk_idx > 0 and prev_chunk_images is not None:
                        carry_prefix = (
                            align_frame_count(min(int(vae_reencode_carry_length), int(prev_chunk_images.shape[0])))
                            if vae_reencode_carry_test else _KEYFRAME_INJECTION_FRAMES
                        )
                    used_guide_frames = set()
                    for guide_no, entry in enumerate(this_chunk_data.get("localGuides") or [], 1):
                        if not entry or not (entry.get("file") or entry.get("image_b64")):
                            continue
                        try:
                            entry_chunk = chunk_idx + 1
                            visible_time = float(entry.get("time", 0.0))
                        except (TypeError, ValueError):
                            raise ValueError(f"Hybrid Guide {guide_no} has an invalid chunk or time value.")
                        if visible_time <= 0.0 or visible_time >= float(chunk_len_seconds):
                            raise ValueError(
                                f"Hybrid Guide {guide_no} time must be greater than 0 and less than "
                                f"Chunk {entry_chunk}'s {chunk_len_seconds:.2f}s visible duration."
                            )
                        guide_image = _load_character_image(entry)
                        if guide_image is None:
                            raise ValueError(f"Hybrid Guide {guide_no} has no readable image.")
                        frame_idx = carry_prefix + int(round(visible_time * 24.0))
                        if frame_idx <= 0 or frame_idx >= chunk_length - 1:
                            raise ValueError(f"Hybrid Guide {guide_no} resolves outside the usable frame range.")
                        if frame_idx in used_guide_frames:
                            raise ValueError(f"Two Hybrid Guides resolve to frame {frame_idx} in Chunk {entry_chunk}.")
                        used_guide_frames.add(frame_idx)
                        chunk_guides.append({
                            "image": guide_image[:1], "frame_idx": frame_idx,
                            "visible_time": visible_time,
                            "description": (entry.get("description") or "").strip(),
                            "guide_number": guide_no,
                        })
                    chunk_guides.sort(key=lambda item: item["frame_idx"])
                chunk_guide_prompt_lines = []
                if chunk_generation_mode in (MODE_REFERENCE, MODE_HYBRID) and not use_hybrid_chunk:
                    chunk_subject_lines = list(subject_lines)
                    chunk_subject_tags = [f"<Subject {i + 1}>" for i in range(subject_count)]

                    subject_shot_appearances = _find_subject_shot_appearances(chunk_segments)
                    total_shots = sum(1 for s in chunk_segments if (s.get("prompt") or "").strip())
                    chunk_retention_lines = [
                        f"<Subject {subject_n}> {_presence_phrase(subject_n, subject_shot_appearances, total_shots)}: "
                        f"{retention} - matches `<Picture {picture_n}>`."
                        for subject_n, picture_n, retention in subject_retention_meta
                    ]
                    chunk_audio_subject_lines = []
                    chunk_audio_retention_lines = []
                    task_flags = set()

                    speaker_assign = {}
                    for seg in chunk_segments:
                        if not (seg.get("prompt") or "").strip():
                            continue
                        for char_idx in _seg_all_speaker_indices(seg):
                            if char_idx in subject_number_by_char_index:
                                subj_n = subject_number_by_char_index[char_idx]
                                if subj_n not in speaker_assign:
                                    speaker_assign[subj_n] = len(speaker_assign) + 1

                    chunk_ref_videos = {}
                    chunk_ref_video_audios = {}
                    video_slot = 0
                    video_continuity_tag = None
                    audio_tag_counter = 0
                    if False and prev_chunk_images is not None:
                        chunk_ref_videos[f"ref_video_{video_slot}"] = prev_chunk_images[-_CHUNK_CONTINUITY_REF_FRAMES:]
                        video_continuity_tag = f"<Video {video_slot + 1}>"
                        chunk_retention_lines.append(
                            f"{video_continuity_tag} (continuation source): fully_preserved - continues directly "
                            "from the immediately preceding shot's final moment, same action and camera framing. "
                            "The action shown in this reference has already fully happened and finished — do not "
                            "repeat, re-enact, or continue performing it; begin this shot from its ending state "
                            "and move on to new action only."
                        )
                        task_flags.add("video continuation")
                        video_slot += 1
                    for v, paired_audio, meta, ui_idx in chunk_user_ref_videos:
                        if video_slot > 2:
                            log.warning("[MuseMinimaxDirector] ref_video slots full (3 max, one reserved for chunk "
                                        "carry-over) — dropping an extra user-provided reference video.")
                            break
                        tag_n = video_slot + 1
                        chunk_ref_videos[f"ref_video_{video_slot}"] = v
                        role = meta.get("role") or "reference"
                        if role == "editing_source":
                            task_flags.add("video editing")
                        elif role == "continuation_source":
                            task_flags.add("video continuation")
                        v_desc = (meta.get("description") or "").strip()
                        v_retention = meta.get("retention") or ("fully_preserved" if v_desc else "weak_reference")
                        if v_desc:
                            subj_n = len(chunk_subject_tags) + 1
                            chunk_subject_tags.append(f"<Subject {subj_n}>")
                            chunk_subject_lines.append(f"<Subject {subj_n}> is {v_desc} (from `<Video {tag_n}>`).")
                            chunk_retention_lines.append(f"<Subject {subj_n}> (from `<Video {tag_n}>`): {v_retention} - {v_desc}.")
                        else:
                            if v_retention == "partially_preserved":
                                chunk_retention_lines.append(
                                    f"`<Video {tag_n}>` (editing source): {v_retention} - the original subject "
                                    f"in `<Video {tag_n}>` is completely removed and replaced by the character "
                                    "reference(s) provided, while the exact body motion, choreography, timing, "
                                    f"camera movement, and environment from `<Video {tag_n}>` are preserved."
                                )
                            elif v_retention == "fully_preserved":
                                chunk_retention_lines.append(
                                    f"`<Video {tag_n}>` (source video): {v_retention} - the video's visible "
                                    "content, motion, camera movement, and environment are reproduced closely, "
                                    f"matching `<Video {tag_n}>`."
                                )
                            elif v_retention == "attribute_transfer":
                                chunk_retention_lines.append(
                                    f"`<Video {tag_n}>` (attribute source): {v_retention} - a specific attribute "
                                    f"(e.g. clothing, footwear) is transferred from `<Video {tag_n}>` onto the "
                                    "target subject, while all other visible content, motion, camera movement, "
                                    f"and timing are preserved from `<Video {tag_n}>`."
                                )
                            else:
                                chunk_retention_lines.append(
                                    f"`<Video {tag_n}>` (motion/camera reference): {v_retention} - guides motion, "
                                    "camera movement, and performance timing; no visible scene, environment, or "
                                    "on-screen content from this video is reused."
                                )
                        if paired_audio is not None:
                            chunk_ref_video_audios[f"ref_video_audio_{video_slot}"] = paired_audio
                            audio_tag_counter += 1
                            chunk_audio_subject_lines.append(f"<Audio {audio_tag_counter}> is the audio of `<Video {tag_n}>`.")
                            av_retention = meta.get("audioRetention") or "reference"
                            if av_retention == "fully_copy":
                                chunk_audio_retention_lines.append(
                                    f"<Audio {audio_tag_counter}>: fully_copy - <Audio {audio_tag_counter}> is "
                                    "reused 1:1 as the target video's complete final audio track."
                                )
                                task_flags.add("audio reuse")
                            elif av_retention == "partially_copy":
                                chunk_audio_retention_lines.append(
                                    f"<Audio {audio_tag_counter}>: partially_copy - selected layers of "
                                    f"<Audio {audio_tag_counter}> (e.g. rhythm/beat) are carried over into the "
                                    "target video's final audio."
                                )
                                task_flags.add("audio reuse")
                            elif av_retention == "weak_reference":
                                chunk_audio_retention_lines.append(
                                    f"<Audio {audio_tag_counter}>: weak_reference - only broad similarity in "
                                    f"category or atmosphere from <Audio {audio_tag_counter}> is retained."
                                )
                                task_flags.add("audio reference")
                            else:
                                chunk_audio_retention_lines.append(
                                    f"<Audio {audio_tag_counter}>: reference - guides tone, rhythm, and delivery "
                                    "without copying the original signal."
                                )
                                task_flags.add("audio reference")
                        video_slot += 1

                    chunk_ref_audios = {}
                    voice_audio_tag_by_subject = {}
                    audio_slot = 0
                    carry_audio_tag = None
                    has_fully_copied_audio = any(
                        (meta.get("retention") or "reference") == "fully_copy"
                        for _clip_audio, meta, _ui_idx in chunk_user_ref_audios
                    )
                    if prev_chunk_audio is not None and not has_fully_copied_audio:
                        tail_sr = prev_chunk_audio["sample_rate"]
                        tail_samples = min(prev_chunk_audio["waveform"].shape[-1], int(4.0 * tail_sr))
                        tail_wave = prev_chunk_audio["waveform"][..., -tail_samples:]
                        chunk_ref_audios[f"ref_audio_{audio_slot}"] = {"waveform": tail_wave, "sample_rate": tail_sr}
                        audio_tag_counter += 1
                        carry_audio_tag = f"<Audio {audio_tag_counter}>"
                        chunk_audio_subject_lines.append(f"{carry_audio_tag} is the tail end of the previous shot's own score/ambience.")
                        chunk_audio_retention_lines.append(
                            f"{carry_audio_tag} (previous shot's tail): partially_copy - the tail end of the "
                            "previous shot's own score/ambience continues into this one."
                        )
                        task_flags.add("audio reuse")
                        audio_slot += 1
                    for clip_audio, meta, ui_idx in chunk_user_ref_audios:
                        if audio_slot > 2:
                            log.warning("[MuseMinimaxDirector] ref_audio slots full (3 max, one reserved for chunk "
                                        "carry-over once a chunk has a predecessor) — dropping an extra reference audio clip.")
                            break
                        chunk_ref_audios[f"ref_audio_{audio_slot}"] = clip_audio
                        audio_tag_counter += 1
                        a_desc = (meta.get("description") or "").strip()
                        a_retention = meta.get("retention") or "reference"
                        paired_subj_n = subject_number_by_char_index.get(ui_idx)
                        if a_retention == "reference" and paired_subj_n is not None:
                            voice_audio_tag_by_subject[paired_subj_n] = audio_tag_counter
                        if a_retention == "fully_copy" and paired_subj_n is not None:
                            sx = speaker_assign.get(paired_subj_n)
                            sx_suffix = f" (S{sx})" if sx else ""
                            chunk_audio_subject_lines.append(
                                f"<Audio {audio_tag_counter}> is the complete source song and exact performance "
                                f"timeline for <Subject {paired_subj_n}>{sx_suffix}."
                            )
                        elif a_retention == "fully_copy":
                            chunk_audio_subject_lines.append(
                                f"<Audio {audio_tag_counter}> is the complete source song and exact performance "
                                "timeline reused as this chunk's final audio track."
                            )
                        elif paired_subj_n is not None:
                            sx = speaker_assign.get(paired_subj_n)
                            sx_suffix = f" (S{sx})" if sx else ""
                            chunk_audio_subject_lines.append(
                                f"<Audio {audio_tag_counter}> is the voice-timbre reference for `<Subject {paired_subj_n}>`{sx_suffix}.")
                        elif a_desc:
                            chunk_audio_subject_lines.append(f"<Audio {audio_tag_counter}> is the voice-timbre reference described as: {a_desc}.")
                        else:
                            chunk_audio_subject_lines.append(f"<Audio {audio_tag_counter}> is a voice-timbre reference.")
                        if a_retention == "fully_copy":
                            chunk_audio_retention_lines.append(
                                f"<Audio {audio_tag_counter}>: fully_copy - <Audio {audio_tag_counter}> is reused "
                                "1:1 as the target video's complete final audio track."
                            )
                        elif a_desc:
                            chunk_audio_retention_lines.append(
                                f"<Audio {audio_tag_counter}>: {a_retention} - {a_desc}"
                            )
                        else:
                            if a_retention == "partially_copy":
                                chunk_audio_retention_lines.append(
                                    f"<Audio {audio_tag_counter}>: partially_copy - select layers of the "
                                    f"original delivery in <Audio {audio_tag_counter}> (e.g. timbre, rhythm) "
                                    "are carried over, while the rest of the performance is generated fresh."
                                )
                            elif a_retention == "weak_reference":
                                chunk_audio_retention_lines.append(
                                    f"<Audio {audio_tag_counter}>: weak_reference - only broad similarity in "
                                    "category or atmosphere is retained."
                                )
                            else:
                                chunk_audio_retention_lines.append(
                                    f"<Audio {audio_tag_counter}>: reference - the target speaker follows "
                                    f"<Audio {audio_tag_counter}>'s voice timbre and measured delivery "
                                    "without copying the original signal."
                                )
                        task_flags.add("audio reuse" if a_retention in ("fully_copy", "partially_copy") else "audio reference")
                        audio_slot += 1

                    chunk_ref_images = dict(char_ref_images)
                    next_slot = bg_index
                    shot1_prefix = ""
                    use_generated_picture_anchor = (
                        prev_chunk_images is not None and not vae_reencode_carry_test
                    )
                    if use_generated_picture_anchor:
                        last_frame_still = prev_chunk_images[-1:]
                        chunk_ref_images[f"ref_image_{next_slot}"] = last_frame_still
                        anchor_n = next_slot + 1
                        chunk_retention_lines.append(
                            f"`<Picture {anchor_n}>` ([Shot 1] first-frame anchor): fully_preserved - the exact "
                            "framing, pose, and camera angle at the end of the previous shot."
                        )
                        task_flags.add("keyframe completion")
                        shot1_prefix = (
                            f"The shot begins from `<Picture {anchor_n}>`, continuing directly from the previous "
                            "shot's exact framing and pose — the camera must not reposition, zoom, pan, or "
                            "reframe relative to that image; hold the same camera position and lens distance "
                            "before any movement described below begins. There is exactly one instance of this "
                            "Subject in the frame — do not render a second copy, duplicate, double-exposure, or "
                            "any other person; the scene contains this one person only, throughout. "
                        )
                        next_slot += 1

                    chunk_location = None
                    if mode == MODE_HYBRID:
                        chunk_location = next((
                            entry for entry in (this_chunk_data.get("localLocations") or [])
                            if entry and (entry.get("file") or entry.get("image_b64"))
                        ), None)
                        if chunk_location is None:
                            chunk_location = next((
                                entry for entry in locations
                                if entry and (entry.get("file") or entry.get("image_b64"))
                            ), None)
                    else:
                        chunk_location = _resolve_location_for_chunk(locations, chunk_idx + 1)
                    if chunk_location:
                        if next_slot >= 9:
                            raise ValueError("Reference-image limit exceeded: Ref images, Location, continuity anchor and Hybrid Guides share H3's 9 image slots.")
                        tensor = _load_character_image(chunk_location)
                        if tensor is not None:
                            tensor = _fit_reference_image(tensor, width, height, chunk_location.get("fit", "original"))
                            chunk_ref_images[f"ref_image_{next_slot}"] = tensor
                            loc_picture_n = next_slot + 1
                            loc_subj_n = len(chunk_subject_tags) + 1
                            chunk_subject_tags.append(f"<Subject {loc_subj_n}>")
                            loc_desc = (chunk_location.get("description") or "").strip()
                            if loc_desc:
                                chunk_subject_lines.append(f"<Subject {loc_subj_n}> is {loc_desc} (from `<Picture {loc_picture_n}>`).")
                            else:
                                chunk_subject_lines.append(f"<Subject {loc_subj_n}> is the setting shown in `<Picture {loc_picture_n}>`.")
                            loc_retention = chunk_location.get("retention") or "fully_preserved"
                            loc_presence = _presence_phrase(loc_subj_n, subject_shot_appearances, total_shots)
                            chunk_retention_lines.append(
                                f"<Subject {loc_subj_n}> {loc_presence}: {loc_retention} - matches `<Picture {loc_picture_n}>`.")
                            next_slot += 1

                    for guide in chunk_guides:
                        if next_slot >= 9:
                            raise ValueError(
                                "Hybrid guide/reference limit exceeded: characters, location, continuity "
                                "anchor and guide images together must fit within H3's 9 image slots."
                            )
                        chunk_ref_images[f"ref_image_{next_slot}"] = guide["image"]
                        picture_n = next_slot + 1
                        desc = guide["description"] or "the exact subject, scene, composition and camera framing shown"
                        chunk_subject_lines.append(
                            f"<Picture {picture_n}> is Hybrid Guide {guide['guide_number']} for frame "
                            f"{guide['frame_idx']}: {desc}."
                        )
                        chunk_retention_lines.append(
                            f"<Picture {picture_n}> (timed guide at frame {guide['frame_idx']}): "
                            f"fully_preserved - match its subject, scene, composition and camera framing."
                        )
                        chunk_guide_prompt_lines.append(
                            f"[Hybrid Guide {guide['guide_number']} — frame {guide['frame_idx']}] At frame "
                            f"{guide['frame_idx']} (visible {guide['visible_time']:.2f}s), reach "
                            f"<Picture {picture_n}>: {desc}."
                        )
                        next_slot += 1
                    task_bits = ["reference generation"]
                    for t in ("video editing", "video continuation", "keyframe completion", "audio reuse", "audio reference"):
                        if t in task_flags:
                            task_bits.append(t)
                    summary_line = f"[{' + '.join(task_bits)}] " + _build_summary_sentence(
                        chunk_subject_tags, video_continuity_tag, carry_audio_tag)
                    if voice_audio_tag_by_subject:
                        voice_links = [
                            f"<Audio {audio_n}> as the voice-timbre reference for <Subject {subject_n}>"
                            for subject_n, audio_n in voice_audio_tag_by_subject.items()
                        ]
                        summary_line += " The dialogue uses " + ", and ".join(voice_links) + "."

                    shot_lines = []
                    shot_idx = 0
                    for seg in chunk_segments:
                        text = (seg.get("prompt") or "").strip()
                        if not text:
                            continue
                        shot_idx += 1
                        line_speakers = _seg_dialogue_speaker_indices(seg)
                        speaker_idxs = _seg_all_speaker_indices(seg)
                        tagged_any = False
                        for char_idx in speaker_idxs:
                            subj_n = subject_number_by_char_index.get(char_idx)
                            s_n = speaker_assign.get(subj_n) if subj_n is not None else None
                            if not s_n:
                                continue
                            subj_tag = f"<Subject {subj_n}>"
                            if subj_tag in text:
                                text = text.replace(subj_tag, f"{subj_tag} (S{s_n})")
                                tagged_any = True
                        if line_speakers is None and not tagged_any and len(speaker_idxs) == 1:
                            subj_n = subject_number_by_char_index.get(speaker_idxs[0])
                            s_n = speaker_assign.get(subj_n) if subj_n is not None else None
                            if s_n:
                                if shot_idx == 1 and shot1_prefix:
                                    text = f"<Subject {subj_n}> (S{s_n}): {text}"
                                else:
                                    text = f"<Subject {subj_n}> (S{s_n}) continues: {text}"
                        if line_speakers is not None:
                            speaker_ids = []
                            dialogue_subject_ids = []
                            dialogue_audio_ids = []
                            for char_idx in line_speakers:
                                subj_n = subject_number_by_char_index.get(char_idx) if isinstance(char_idx, int) else None
                                dialogue_subject_ids.append(subj_n)
                                dialogue_audio_ids.append(voice_audio_tag_by_subject.get(subj_n))
                                speaker_ids.append(speaker_assign.get(subj_n) if subj_n is not None else None)
                            text = _wrap_dialogue(
                                text, dialogue_language, speaker_ids,
                                dialogue_subject_ids, dialogue_audio_ids)
                        else:
                            text = _wrap_dialogue(text, dialogue_language)
                        if shot_idx == 1:
                            shot_lines.append(f"[Shot 1] {shot1_prefix}{text}")
                        else:
                            start_in_chunk = max(0.0, seg.get("_abs_start", 0.0) - chunk_start_sec)
                            shot_lines.append(f"[Shot {shot_idx}] At {_format_timestamp(start_in_chunk)}, {text}")

                    shot_lines.extend(chunk_guide_prompt_lines)

                    soundscape_text = (this_chunk_data.get("overall_soundscape") or "").strip()
                    music_text = (this_chunk_data.get("non_diegetic_music") or "").strip()
                    if carry_audio_tag:
                        suffix = f"The copied ambience layer from `{carry_audio_tag}` continues throughout."
                        soundscape_text = (soundscape_text + " " + suffix) if soundscape_text else suffix

                    chunk_prompt = _assemble_six_section_prompt(
                        chunk_subject_lines + chunk_audio_subject_lines, summary_line,
                        chunk_retention_lines + chunk_audio_retention_lines,
                        style_line, shot_lines, soundscape_text, music_text,
                    )

                if chunk_generation_mode == MODE_FIRST_LAST or use_hybrid_chunk:
                    base_shot_lines, base_last_shot = _build_base_mode_shot_lines(
                        chunk_segments, chunk_start_sec, dialogue_language)
                    if chunk_guides:
                        for guide in chunk_guides:
                            slot = len(chunk_ref_images)
                            if slot >= 9:
                                raise ValueError("Hybrid guide images exceed H3's 9 image-reference slots.")
                            chunk_ref_images[f"ref_image_{slot}"] = guide["image"]
                            picture_n = slot + 1
                            desc = guide["description"] or "the exact subject, scene, composition and camera framing shown"
                            guide_line = (
                                f"[Hybrid Guide {guide['guide_number']} — frame {guide['frame_idx']}] At frame "
                                f"{guide['frame_idx']} (visible {guide['visible_time']:.2f}s), reach "
                                f"<Picture {picture_n}>: {desc}."
                            )
                            base_shot_lines.append(guide_line)
                            chunk_guide_prompt_lines.append(guide_line)
                    keyframe_line = _build_keyframe_alignment_line(
                        chunk_first is not None, chunk_last is not None, base_last_shot, chunk_len_seconds)
                    if keyframe_line:
                        keyframe_line += base_continuity_extra
                    base_soundscape_text = (this_chunk_data.get("overall_soundscape") or "").strip()
                    if base_soundscape_note:
                        base_soundscape_text = (
                            f"{base_soundscape_text} {base_soundscape_note}" if base_soundscape_text
                            else base_soundscape_note
                        )
                    base_music_text = (this_chunk_data.get("non_diegetic_music") or "").strip()
                    chunk_prompt = _assemble_base_mode_prompt(
                        keyframe_line, style_line, base_shot_lines, base_soundscape_text, base_music_text)

                prompt_gen_text = (this_chunk_data.get("prompt_gen_committed_text") or "").strip()
                if chunk_generation_mode in (MODE_REFERENCE, MODE_HYBRID) and not use_hybrid_chunk and this_chunk_data.get("prompt_gen_enabled") and prompt_gen_text:
                    chunk_prompt = prompt_gen_text
                elif use_prompt_override and (prompt_override or "").strip():
                    chunk_prompt = _select_chunk_from_prompt_override(prompt_override, chunk_idx, num_chunks)
                for guide_line in chunk_guide_prompt_lines:
                    if guide_line not in chunk_prompt:
                        chunk_prompt += "\n" + guide_line
                if chunk_lip_sync_audio is not None and chunk_idx > 0:
                    continuation_instruction = (
                        "CONTINUATION REQUIREMENT: Continue the preceding footage as one "
                        "uninterrupted take. Preserve the exact boundary pose, expression, "
                        "framing, camera axis, scale, lighting, environment state and camera "
                        "motion; do not restart or reinterpret the shot."
                    )
                    detail_marker = "detailed_description:\n"
                    if detail_marker in chunk_prompt:
                        chunk_prompt = chunk_prompt.replace(
                            detail_marker,
                            detail_marker + continuation_instruction + "\n",
                            1,
                        )
                    else:
                        chunk_prompt += "\n" + continuation_instruction
                compiled_prompts.append(f"--- Chunk {chunk_idx + 1}/{num_chunks} (~{chunk_len_seconds:.1f}s) ---\n{chunk_prompt}")

                log.info("[MuseMinimaxDirector] chunk %d/%d, seed=%d, length=%d frames, video_carry=%s, audio_carry=%s, hybrid=%s",
                          chunk_idx + 1, num_chunks, pass_seed, chunk_length, prev_chunk_images is not None,
                          prev_chunk_audio is not None, use_hybrid_chunk)

                try:
                    import comfy.model_management as _mm
                    _mm.unload_all_models()
                except Exception:
                    log.warning("[MuseMinimaxDirector] chunk %d: could not unload before "
                                "text encoding — continuing anyway.", chunk_idx + 1)

                if use_hybrid_chunk and chunk_guides:
                    out = _execute_comfy_node(
                        MiniMaxH3HybridRefAndKeyframe,
                        clip=clip, vae=vae, audio_vae=audio_vae, prompt=chunk_prompt,
                        width=width, height=height, length=chunk_length, ref_image_size=ref_image_size,
                        first_frame=chunk_first, last_frame=chunk_last,
                        ref_images=chunk_ref_images if chunk_ref_images else None,
                        guide_frames=chunk_guides,
                        also_ref_first_frame=False,
                    )
                    chunk_shifted_model = shifted_model_fl2va
                elif use_hybrid_chunk:
                    out = _execute_comfy_node(
                        MiniMaxH3ImageToVideo,
                        clip=clip, vae=vae, prompt=chunk_prompt,
                        width=width, height=height, length=chunk_length,
                        first_frame=chunk_first, last_frame=chunk_last,
                    )
                    chunk_shifted_model = shifted_model_fl2va
                elif chunk_guides:
                    out = _execute_comfy_node(
                        MiniMaxH3HybridRefAndKeyframe,
                        clip=clip, vae=vae, audio_vae=audio_vae, prompt=chunk_prompt,
                        width=width, height=height, length=chunk_length, ref_image_size=ref_image_size,
                        first_frame=chunk_first, last_frame=chunk_last,
                        ref_images=chunk_ref_images if chunk_ref_images else None,
                        ref_videos=chunk_ref_videos if chunk_ref_videos else None,
                        ref_video_audios=chunk_ref_video_audios if chunk_ref_video_audios else None,
                        ref_audios=chunk_ref_audios if chunk_ref_audios else None,
                        guide_frames=chunk_guides,
                        also_ref_first_frame=False,
                    )
                    chunk_shifted_model = shifted_model_fl2va if shifted_model_fl2va is not None else shifted_model
                elif chunk_generation_mode == MODE_REFERENCE:
                    out = _execute_comfy_node(
                        MiniMaxH3ReferenceToVideo,
                        clip=clip, vae=vae, audio_vae=audio_vae, prompt=chunk_prompt,
                        width=width, height=height, length=chunk_length, ref_image_size=ref_image_size,
                        ref_images=chunk_ref_images if chunk_ref_images else None,
                        ref_videos=chunk_ref_videos if chunk_ref_videos else None,
                        ref_video_audios=chunk_ref_video_audios if chunk_ref_video_audios else None,
                        ref_audios=chunk_ref_audios if chunk_ref_audios else None,
                    )
                    chunk_shifted_model = shifted_model
                else:
                    out = _execute_comfy_node(
                        MiniMaxH3ImageToVideo,
                        clip=clip, vae=vae, prompt=chunk_prompt,
                        width=width, height=height, length=chunk_length,
                        first_frame=chunk_first, last_frame=chunk_last,
                    )
                    chunk_shifted_model = shifted_model_fl2va if shifted_model_fl2va is not None else shifted_model
                positive, latent = _unpack_node_result(out)[:2]

                raw_carry_stage1_source = (
                    prev_chunk_stage1_context_latent if two_stage_sampling else prev_chunk_final_context_latent
                )
                if (raw_latent_carry_test and chunk_idx > 0 and chunk_lip_sync_audio is None
                        and raw_carry_stage1_source is not None):
                    # Ported from the Beta Director's raw_latent_carry_test — see that
                    # widget's own tooltip for the full reasoning. Copies the previous
                    # chunk's own raw sampled latent (no VAE decode/re-encode round trip)
                    # straight into this chunk's opening latent and hard-freezes it via
                    # MiniMaxH3GeneratedAVMaskedContext. Matched by resolution rather than
                    # resized: prev_chunk_stage1_context_latent is the previous chunk's own
                    # Stage-1 (low-res) output, already the same shape this chunk's own
                    # fresh Stage-1 latent starts at.
                    latent, carry_trim_frames = _unpack_node_result(_execute_comfy_node(
                        MiniMaxH3GeneratedAVMaskedContext,
                        latent=latent, source_latent={"samples": raw_carry_stage1_source["samples"]},
                        context_length=int(vae_reencode_carry_length), audio_feather_ticks=8,
                    ))[:2]
                    chunk_carry_trim_frames = int(carry_trim_frames)
                    log.info(
                        "[MuseMinimaxDirector] chunk %d %s raw-latent carry: requested %d frames, "
                        "delivered-head trim=%d", chunk_idx + 1,
                        "Stage 1" if two_stage_sampling else "single-stage",
                        int(vae_reencode_carry_length), chunk_carry_trim_frames,
                    )
                elif (vae_reencode_carry_test and chunk_idx > 0 and prev_chunk_images is not None
                        and chunk_lip_sync_audio is None):
                    carry_n = align_frame_count(min(int(vae_reencode_carry_length), int(prev_chunk_images.shape[0])))
                    tail_pixels = prev_chunk_images[-carry_n:]
                    tail_pixels = _fit_image_to_target(tail_pixels, width, height, "stretch")
                    tail_video_latent = _unpack_node_result(_execute_comfy_node(
                        VAEEncode, pixels=tail_pixels, vae=vae,
                    ))[0]
                    if vae_reencode_carry_video_only_test:
                        latent, carry_trim_frames = _video_only_carry_inject(
                            latent, tail_video_latent["samples"], carry_n)
                    else:
                        source_latent = {"samples": tail_video_latent["samples"]}
                        if prev_chunk_audio is not None and prev_chunk_audio["waveform"].shape[-1] > 0:
                            carry_sr = prev_chunk_audio["sample_rate"]
                            carry_samples = min(
                                int(round(carry_n / 24.0 * carry_sr)), prev_chunk_audio["waveform"].shape[-1],
                            )
                            tail_waveform = prev_chunk_audio["waveform"][..., -carry_samples:]
                            tail_audio_latent = _unpack_node_result(_execute_comfy_node(
                                VAEEncodeAudio, audio={"waveform": tail_waveform, "sample_rate": carry_sr}, vae=audio_vae,
                            ))[0]
                            source_latent = {"samples": (tail_video_latent["samples"], tail_audio_latent["samples"])}
                        latent, carry_trim_frames = _unpack_node_result(_execute_comfy_node(
                            MiniMaxH3GeneratedAVMaskedContext,
                            latent=latent, source_latent=source_latent,
                            context_length=carry_n, audio_feather_ticks=8,
                        ))[:2]
                    chunk_carry_trim_frames = int(carry_trim_frames)
                    log.info("[MuseMinimaxDirector] chunk %d vae_reencode_carry%s: %d px re-encoded tail, "
                             "trim=%d frames", chunk_idx + 1,
                             " (VIDEO-ONLY TEST)" if vae_reencode_carry_video_only_test else "",
                             carry_n, chunk_carry_trim_frames)

                chunk_lip_sync_exact_audio = None
                if chunk_lip_sync_audio is not None:
                    if MiniMaxH3SongMaskedAVContext is None:
                        raise RuntimeError(
                            "Lip Sync requires 'H3 Song Audio + Masked Video Context' "
                            "(ComfyUI-H3-Motion-Context-MultiRef), but it is not registered. "
                            "Install/enable it and restart ComfyUI."
                        )
                    requested_context = (
                        int(vae_reencode_carry_length)
                        if chunk_idx > 0 and prev_chunk_images is not None else 0
                    )
                    visible_overlap = max(
                        0, requested_context - int(prev_lip_sync_grid_overrun),
                    )
                    raw_clip_start = max(
                        0.0,
                        float(chunk_start_sec) - visible_overlap / 24.0,
                    )
                    song_kwargs = {}
                    if requested_context > 0:
                        song_kwargs["vae"] = vae
                        song_kwargs["source_frames"] = prev_chunk_images
                    song_out = _unpack_node_result(_execute_comfy_node(
                        MiniMaxH3SongMaskedAVContext,
                        latent=latent,
                        audio_vae=audio_vae,
                        master_audio=chunk_lip_sync_master_audio,
                        clip_start_seconds=raw_clip_start,
                        context_length=requested_context,
                        source_fps=24.0,
                        crop="disabled",
                        **song_kwargs,
                    ))
                    latent = song_out[0]
                    chunk_carry_trim_frames = int(song_out[1])
                    chunk_lip_sync_exact_audio = chunk_lip_sync_audio
                    log.info(
                        "[MuseMinimaxDirector] Chunk %d Lip Sync master-song masked context ACTIVE "
                        "(raw start %.3fs, protected=%d, visible overlap=%d frames).",
                        chunk_idx + 1, raw_clip_start, chunk_carry_trim_frames, visible_overlap,
                    )

                try:
                    import comfy.model_management as _mm
                    _mm.unload_all_models()
                except Exception:
                    log.warning("[MuseMinimaxDirector] chunk %d: could not unload before "
                                "sampling — continuing anyway.", chunk_idx + 1)

                guider = _unpack_node_result(_execute_comfy_node(BasicGuider, model=chunk_shifted_model, conditioning=positive))[0]
                full_sigmas = _unpack_node_result(_execute_comfy_node(
                    BasicScheduler, model=chunk_shifted_model, scheduler=scheduler, steps=steps, denoise=1.0,
                ))[0]

                if not two_stage_sampling:
                    chunk_stage1_latent = None
                    chunk_stage1_raw_context_latent = None
                    noise = _unpack_node_result(_execute_comfy_node(RandomNoise, noise_seed=pass_seed))[0]
                    sampled = _unpack_node_result(_execute_comfy_node(
                        SamplerCustomAdvanced, noise=noise, guider=guider, sampler=sampler,
                        sigmas=full_sigmas, latent_image=latent,
                    ))[0]
                else:
                    # Reference workflow's exact structure, ported from the TwoStage
                    # Combo node build (verified directly against its own node graph,
                    # not re-derived): a few steps at this chunk's normal resolution,
                    # a direct latent-space upscale of the video half only, one more
                    # near-single-point-sigma pass on the upscaled video alone (reusing
                    # pass 1's noise/seed) before recombining with audio, then the real
                    # final pass — DisableNoise, not reused noise — finishes the
                    # remaining steps on the recombined AV latent.
                    split_step = max(1, min(int(two_stage_first_pass_steps), steps - 1))
                    high_sigmas, low_sigmas = _unpack_node_result(_execute_comfy_node(
                        SplitSigmas, sigmas=full_sigmas, step=split_step,
                    ))[:2]

                    noise1 = _unpack_node_result(_execute_comfy_node(RandomNoise, noise_seed=pass_seed))[0]
                    pass1_raw, pass1_denoised = _unpack_node_result(_execute_comfy_node(
                        SamplerCustomAdvanced, noise=noise1, guider=guider, sampler=sampler,
                        sigmas=high_sigmas, latent_image=latent,
                    ))[:2]
                    chunk_stage1_raw_context_latent = dict(pass1_denoised)

                    if two_stage_seed_hunt_latent_only:
                        sampled = pass1_denoised
                        audio_carry_raw = _unpack_node_result(_execute_comfy_node(
                            LTXVSeparateAVLatent, av_latent=pass1_raw,
                        ))[1]
                        chunk_stage1_latent = dict(pass1_denoised)
                        chunk_stage1_latent["_muse_two_stage_raw_audio"] = audio_carry_raw
                        chunk_stage1_latent["_muse_seed_used"] = int(pass_seed)
                        chunk_stage1_latent["_muse_first_pass_steps_used"] = int(split_step)
                        chunk_stage1_latent["_muse_steps_used"] = int(steps)
                    else:
                        chunk_stage1_latent = None

                    if not two_stage_seed_hunt_latent_only:
                        video_for_upscale = _unpack_node_result(_execute_comfy_node(
                            LTXVSeparateAVLatent, av_latent=pass1_denoised,
                        ))[0]
                        audio_carry = _unpack_node_result(_execute_comfy_node(
                            LTXVSeparateAVLatent, av_latent=pass1_raw,
                        ))[1]

                        video_samples = video_for_upscale["samples"]
                        cur_h_latent, cur_w_latent = video_samples.shape[-2], video_samples.shape[-1]

                        try:
                            import comfy.model_management as _mm
                            _mm.unload_all_models()
                        except Exception:
                            log.warning("[MuseMinimaxDirectorV1_4] chunk %d: could not unload "
                                        "the main model before the Stage-2 upscaler — "
                                        "continuing anyway.", chunk_idx + 1)

                        upscaled_result = _unpack_node_result(_execute_comfy_node(
                            MinimaxH3LatentUpscaler3D,
                            latent={"samples": video_samples},
                            model_name=two_stage_latent_upscale_model,
                            mode={"mode": "megapixels", "megapixels": float(two_stage_target_megapixels)},
                            align=CANVAS_MULTIPLE,
                            enable_temporal_chunking=bool(two_stage_enable_temporal_chunking),
                            force_unload=True,
                            device="cuda",
                            precision="fp16",
                        ))[0]
                        upscaled_samples = upscaled_result["samples"]
                        tgt_h, tgt_w = upscaled_samples.shape[-2], upscaled_samples.shape[-1]
                        eff_x = tgt_w / cur_w_latent if cur_w_latent else 0.0
                        eff_y = tgt_h / cur_h_latent if cur_h_latent else 0.0
                        upscaled_video = dict(video_for_upscale)
                        upscaled_video["samples"] = upscaled_samples
                        upscaled_video["noise_mask"] = torch.ones_like(upscaled_samples)
                        log.info(
                            "[MuseMinimaxDirectorV1_4] chunk %d two-stage upscale "
                            "(MinimaxH3LatentUpscaler3D): latent %dx%d -> %dx%d "
                            "(requested %.2f MP, effective %.3fx/%.3fx)",
                            chunk_idx + 1, cur_w_latent, cur_h_latent, tgt_w, tgt_h,
                            float(two_stage_target_megapixels), eff_x, eff_y,
                        )

                        positive_stage2 = positive
                        stage2_guider = guider
                        if chunk_first is not None or chunk_last is not None or chunk_guides:
                            positive_stage2 = _rebuild_keyframe_conditioning_for_stage2(
                                positive_stage2, vae, chunk_first, chunk_last,
                                tgt_w, tgt_h, chunk_length, chunk_guides,
                            )
                            log.info(
                                "[MuseMinimaxDirectorV1_2] chunk %d: rebuilt First/Last-Frame "
                                "keyframe conditioning at the upscaled resolution for Stage 2.",
                                chunk_idx + 1,
                            )
                        positive_stage2 = _rebuild_refs_conditioning_for_stage2(
                            positive_stage2, vae, tgt_w, tgt_h, ref_image_size,
                            chunk_ref_images, chunk_ref_videos,
                        )
                        if positive_stage2 is not positive:
                            stage2_guider = _unpack_node_result(_execute_comfy_node(
                                BasicGuider, model=chunk_shifted_model, conditioning=positive_stage2,
                            ))[0]

                        tiny_sigmas = _unpack_node_result(_execute_comfy_node(
                            SplitSigmas, sigmas=low_sigmas, step=0,
                        ))[0]
                        video_primed = _unpack_node_result(_execute_comfy_node(
                            SamplerCustomAdvanced, noise=noise1, guider=stage2_guider, sampler=sampler,
                            sigmas=tiny_sigmas, latent_image=upscaled_video,
                        ))[0]

                        del pass1_raw, pass1_denoised, video_for_upscale, video_samples
                        del upscaled_samples, upscaled_video, high_sigmas, tiny_sigmas
                        del noise1, full_sigmas
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                        recombined = _unpack_node_result(_execute_comfy_node(
                            LTXVConcatAVLatent, video_latent=video_primed, audio_latent=audio_carry,
                        ))[0]

                        if (raw_latent_carry_test and chunk_idx > 0 and chunk_lip_sync_audio is None
                                and prev_chunk_final_context_latent is not None):
                            # Ported from the Beta Director's raw_latent_carry_test — same
                            # mechanism as the Stage-1 injection above, against the true
                            # final-resolution previous-chunk latent this time (Stage 2's
                            # own target, post-upscale). No new guider needed —
                            # positive_stage2/stage2_guider are untouched, only the latent.
                            recombined, carry_trim_frames = _unpack_node_result(_execute_comfy_node(
                                MiniMaxH3GeneratedAVMaskedContext,
                                latent=recombined,
                                source_latent={"samples": prev_chunk_final_context_latent["samples"]},
                                context_length=int(vae_reencode_carry_length), audio_feather_ticks=8,
                            ))[:2]
                            chunk_carry_trim_frames = int(carry_trim_frames)
                            log.info(
                                "[MuseMinimaxDirector] chunk %d Stage 2 raw-latent carry: requested "
                                "%d frames, delivered-head trim=%d", chunk_idx + 1,
                                int(vae_reencode_carry_length), chunk_carry_trim_frames,
                            )
                        elif (vae_reencode_carry_test and chunk_idx > 0 and prev_chunk_images is not None
                                and chunk_lip_sync_audio is None):
                            carry_n = align_frame_count(min(int(vae_reencode_carry_length), int(prev_chunk_images.shape[0])))
                            tail_pixels = prev_chunk_images[-carry_n:]
                            tail_video_latent = _unpack_node_result(_execute_comfy_node(
                                VAEEncode, pixels=tail_pixels, vae=vae,
                            ))[0]
                            if vae_reencode_carry_video_only_test:
                                recombined, carry_trim_frames = _video_only_carry_inject(
                                    recombined, tail_video_latent["samples"], carry_n)
                            else:
                                source_latent = {"samples": tail_video_latent["samples"]}
                                if prev_chunk_audio is not None and prev_chunk_audio["waveform"].shape[-1] > 0:
                                    carry_sr = prev_chunk_audio["sample_rate"]
                                    carry_samples = min(
                                        int(round(carry_n / 24.0 * carry_sr)), prev_chunk_audio["waveform"].shape[-1],
                                    )
                                    tail_waveform = prev_chunk_audio["waveform"][..., -carry_samples:]
                                    tail_audio_latent = _unpack_node_result(_execute_comfy_node(
                                        VAEEncodeAudio, audio={"waveform": tail_waveform, "sample_rate": carry_sr}, vae=audio_vae,
                                    ))[0]
                                    source_latent = {"samples": (tail_video_latent["samples"], tail_audio_latent["samples"])}
                                recombined, carry_trim_frames = _unpack_node_result(_execute_comfy_node(
                                    MiniMaxH3GeneratedAVMaskedContext,
                                    latent=recombined, source_latent=source_latent,
                                    context_length=carry_n, audio_feather_ticks=8,
                                ))[:2]
                            chunk_carry_trim_frames = int(carry_trim_frames)
                            log.info("[MuseMinimaxDirector] chunk %d vae_reencode_carry (two-stage)%s: %d px "
                                     "re-encoded tail, trim=%d frames", chunk_idx + 1,
                                     " (VIDEO-ONLY TEST)" if vae_reencode_carry_video_only_test else "",
                                     carry_n, chunk_carry_trim_frames)

                        if chunk_lip_sync_audio is not None:
                            requested_context = (
                                int(vae_reencode_carry_length)
                                if chunk_idx > 0 and prev_chunk_images is not None else 0
                            )
                            visible_overlap = max(
                                0, requested_context - int(prev_lip_sync_grid_overrun),
                            )
                            raw_clip_start = max(
                                0.0,
                                float(chunk_start_sec) - visible_overlap / 24.0,
                            )
                            song_kwargs = {}
                            if requested_context > 0:
                                song_kwargs["vae"] = vae
                                song_kwargs["source_frames"] = prev_chunk_images
                            song_out = _unpack_node_result(_execute_comfy_node(
                                MiniMaxH3SongMaskedAVContext,
                                latent=recombined,
                                audio_vae=audio_vae,
                                master_audio=chunk_lip_sync_master_audio,
                                clip_start_seconds=raw_clip_start,
                                context_length=requested_context,
                                source_fps=24.0,
                                crop="disabled",
                                **song_kwargs,
                            ))
                            recombined = song_out[0]
                            chunk_carry_trim_frames = int(song_out[1])
                            chunk_lip_sync_exact_audio = chunk_lip_sync_audio
                            log.info(
                                "[MuseMinimaxDirector] Chunk %d Lip Sync Stage-2 direct latent "
                                "context ACTIVE (raw start %.3fs, protected=%d, visible overlap=%d, direct=%s).",
                                chunk_idx + 1, raw_clip_start, chunk_carry_trim_frames,
                                visible_overlap,
                                False,
                            )

                        noise2 = _unpack_node_result(_execute_comfy_node(DisableNoise))[0]
                        sampled = _unpack_node_result(_execute_comfy_node(
                            SamplerCustomAdvanced, noise=noise2, guider=stage2_guider, sampler=sampler,
                            sigmas=low_sigmas, latent_image=recombined,
                        ))[0]

                if chunk_stage1_latent is not None:
                    last_chunk_stage1_latent = chunk_stage1_latent
                    last_chunk_first = chunk_first
                    last_chunk_last = chunk_last
                    last_chunk_frame_count = chunk_length
                    last_chunk_shifted_model = chunk_shifted_model
                    if run_scout_dir is not None:
                        candidate_dir = os.path.join(run_scout_dir, f"candidate_{candidate_idx}")
                        os.makedirs(candidate_dir, exist_ok=True)
                        torch.save(
                            {
                                "latent": chunk_stage1_latent, "prompt": chunk_prompt,
                                "first_frame": chunk_first, "last_frame": chunk_last,
                                "frame_count": chunk_length,
                                "guide_frames": chunk_guides,
                                "ref_images": chunk_ref_images,
                            },
                            os.path.join(candidate_dir, f"chunk_{chunk_idx + 1:04d}.pt"),
                        )

                chunk_images = _unpack_node_result(_execute_comfy_node(VAEDecode, samples=sampled, vae=vae))[0]
                if chunk_lip_sync_exact_audio is not None:
                    chunk_audio = chunk_lip_sync_exact_audio
                else:
                    chunk_audio = _unpack_node_result(_execute_comfy_node(
                        VAEDecodeAudio, samples=sampled, vae=audio_vae,
                    ))[0]
                if chunk_lip_sync_exact_audio is not None:
                    prev_lip_sync_final_latent = _copy_av_latent_to_cpu(sampled)

                trim_n = 0
                if chunk_idx > 0 and chunk_images.shape[0] > 1:
                    trim_amount = chunk_carry_trim_frames if chunk_carry_trim_frames is not None else _KEYFRAME_INJECTION_FRAMES
                    trim_n = min(trim_amount, chunk_images.shape[0] - 1)
                    if chunk_lip_sync_exact_audio is not None:
                        trim_n = max(
                            0, trim_n - int(prev_lip_sync_grid_overrun),
                        )
                    if chunk_lip_sync_exact_audio is not None and all_images and trim_n > 0:
                        overlap_n = min(
                            trim_n,
                            int(all_images[-1].shape[0]),
                            int(chunk_images.shape[0]),
                        )
                        if overlap_n > 0:
                            previous_visible = all_images[-1]
                            current_overlap = chunk_images[:overlap_n].to(
                                device=previous_visible.device,
                                dtype=previous_visible.dtype,
                            )
                            alpha = torch.linspace(
                                0.0, 1.0, overlap_n + 2,
                                device=previous_visible.device,
                                dtype=previous_visible.dtype,
                            )[1:-1].view(-1, 1, 1, 1)
                            blended_overlap = (
                                previous_visible[-overlap_n:] * (1.0 - alpha)
                                + current_overlap * alpha
                            )
                            all_images[-1] = torch.cat(
                                [previous_visible[:-overlap_n], blended_overlap],
                                dim=0,
                            )
                    new_frames = chunk_images[trim_n:]
                else:
                    new_frames = chunk_images

                n_interp = (
                    0 if chunk_lip_sync_exact_audio is not None
                    else (int(seam_interpolation_frames) if seam_interpolation_frames else 0)
                )
                mid_frame_count = 0
                if chunk_idx > 0 and n_interp > 0 and new_frames.shape[0] > 1 and prev_chunk_images is not None:
                    if RIFE_VFI is None:
                        log.warning("[MuseMinimaxDirector] seam_interpolation_frames=%d but the RIFE VFI "
                                    "node (ComfyUI-Frame-Interpolation) isn't installed — skipping seam "
                                    "smoothing, chunk boundary will be a hard cut.", n_interp)
                    else:
                        n_interp = min(n_interp, new_frames.shape[0] - 1)
                        frame_pair = torch.cat([prev_chunk_images[-1:], new_frames[n_interp:n_interp + 1]], dim=0)
                        rife_out = _unpack_node_result(_execute_comfy_node(
                            RIFE_VFI, ckpt_name="rife49.pth", frames=frame_pair,
                            clear_cache_after_n_frames=10, multiplier=n_interp + 1,
                            fast_mode=True, ensemble=True, scale_factor=1.0,
                            dtype="float32", torch_compile=False, batch_size=1,
                        ))[0]
                        mid_frames = rife_out[1:-1]
                        mid_frame_count = mid_frames.shape[0]
                        if mid_frame_count > 0:
                            new_frames = torch.cat(
                                [mid_frames.to(device=new_frames.device, dtype=new_frames.dtype),
                                 new_frames[mid_frame_count:]], dim=0)
                if chunk_lip_sync_exact_audio is not None:
                    exact_samples = chunk_lip_sync_exact_audio["waveform"].shape[-1]
                    exact_sr = int(chunk_lip_sync_exact_audio["sample_rate"])
                    target_visible_frames = max(
                        1, int(round(exact_samples / float(exact_sr) * 24.0)),
                    )
                    current_lip_sync_grid_overrun = max(
                        0, int(new_frames.shape[0]) - target_visible_frames,
                    )
                    if new_frames.shape[0] > target_visible_frames:
                        new_frames = new_frames[:target_visible_frames]
                    elif new_frames.shape[0] < target_visible_frames:
                        log.warning(
                            "[MuseMinimaxDirector] Chunk %d Lip Sync produced only %d visible "
                            "frames for a %d-frame source-audio window; audio remains untouched.",
                            chunk_idx + 1, new_frames.shape[0], target_visible_frames,
                        )
                    chunk_audio = chunk_lip_sync_exact_audio
                    prev_lip_sync_grid_overrun = current_lip_sync_grid_overrun
                all_images.append(new_frames)
                waveform = chunk_audio["waveform"]
                if trim_n > 0 and chunk_lip_sync_exact_audio is None:
                    audio_trim_samples = round(trim_n / 24.0 * chunk_audio["sample_rate"])
                    audio_trim_samples = min(audio_trim_samples, waveform.shape[-1] - 1)
                    if audio_trim_samples > 0:
                        waveform = waveform[..., audio_trim_samples:]
                if all_waveform is None:
                    all_waveform = waveform
                    audio_sample_rate = chunk_audio["sample_rate"]
                elif mid_frame_count > 0 and chunk_lip_sync_exact_audio is None:
                    extra_samples = round(mid_frame_count / 24.0 * audio_sample_rate)
                    extra_samples = min(extra_samples, all_waveform.shape[-1], waveform.shape[-1])
                    if extra_samples > 0:
                        fade_out = torch.linspace(1.0, 0.0, extra_samples, device=all_waveform.device)
                        fade_in = torch.linspace(0.0, 1.0, extra_samples, device=waveform.device)
                        all_waveform = all_waveform.clone()
                        all_waveform[..., -extra_samples:] *= fade_out
                        waveform = waveform.clone()
                        waveform[..., :extra_samples] *= fade_in
                    all_waveform = torch.cat([all_waveform, waveform], dim=-1)
                else:
                    all_waveform = torch.cat([all_waveform, waveform], dim=-1)

                prev_chunk_images = chunk_images
                prev_chunk_audio = chunk_audio
                if two_stage_sampling and chunk_stage1_raw_context_latent is not None:
                    prev_chunk_stage1_context_latent = chunk_stage1_raw_context_latent
                if not two_stage_seed_hunt_latent_only:
                    prev_chunk_final_context_latent = sampled
                if long_form_enabled and chunk_lip_sync_exact_audio is not None:
                    tail_count = min(int(vae_reencode_carry_length), int(prev_chunk_images.shape[0]))
                    checkpoint_meta = {
                        "width": int(width), "height": int(height), "fps": 24,
                        "seed": int(pass_seed), "sampler": str(sampler_name),
                        "scheduler": str(scheduler), "steps": int(steps),
                        "total_duration": float(duration_seconds),
                        "chunk_size": float(chunk_duration_seconds),
                        "total_chunks": int(num_chunks),
                    }
                    _save_long_form_progress(
                        long_form_project_id, chunk_idx + 1, prev_lip_sync_final_latent,
                        prev_chunk_images[-tail_count:], prev_lip_sync_grid_overrun,
                        new_frames, chunk_audio, checkpoint_meta,
                    )
                    log.info("[MuseMinimaxDirector] Saved chunk %d/%d and replaced the continuation checkpoint.", chunk_idx + 1, num_chunks)

                del out, positive, guider, sampled, latent
                if not two_stage_sampling:
                    del noise, full_sigmas
                elif two_stage_seed_hunt_latent_only:
                    del noise1, full_sigmas, high_sigmas, low_sigmas
                    del pass1_raw, pass1_denoised, audio_carry_raw
                else:
                    del noise2, low_sigmas, audio_carry, video_primed, recombined
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            final_images = torch.cat(all_images, dim=0) if len(all_images) > 1 else all_images[0]
            final_audio = {"waveform": all_waveform, "sample_rate": audio_sample_rate}

            overlay_entry = next((e for _t, _p, e, _idx in user_ref_videos if e.get("overlayOriginalAudio")), None)
            if overlay_entry is not None:
                total_seconds = final_images.shape[0] / 24.0
                overlay_start = float(overlay_entry.get("trimStartSec", 0) or 0)
                overlay_window = dict(overlay_entry)
                overlay_window["trimStartSec"] = overlay_start
                overlay_window["trimEndSec"] = overlay_start + total_seconds
                overlay_audio = _load_ref_audio_clip(overlay_window)
                if overlay_audio is not None:
                    final_audio = overlay_audio
                    log.info("[MuseMinimaxDirector] Embedding %.2fs of the original audio from %s over the "
                             "final output, bypassing whatever H3 itself generated for the audio track.",
                             total_seconds, overlay_entry.get("fileName", "the reference video"))
                else:
                    log.warning("[MuseMinimaxDirector] 'Embed this clip's real audio' was on but the source "
                                "audio couldn't be loaded — keeping H3's own generated audio instead.")

            if last_chunk_stage1_latent is not None:
                last_chunk_stage1_latent = dict(last_chunk_stage1_latent)
                last_chunk_stage1_latent["_muse_keyframe_first_frame"] = last_chunk_first
                last_chunk_stage1_latent["_muse_keyframe_last_frame"] = last_chunk_last
                last_chunk_stage1_latent["_muse_keyframe_frame_count"] = last_chunk_frame_count
                _model_checkpoint_name = None
                try:
                    _model_checkpoint_name = getattr(last_chunk_shifted_model.model, "h3_checkpoint_name", None)
                except Exception:
                    _model_checkpoint_name = None
                if _model_checkpoint_name:
                    last_chunk_stage1_latent["_muse_model_checkpoint_name"] = _model_checkpoint_name
                else:
                    last_chunk_stage1_latent["_muse_model_used"] = last_chunk_shifted_model

            if run_scout_dir is not None and last_chunk_stage1_latent is not None:
                bundle_latent = dict(last_chunk_stage1_latent)
                bundle_latent["_muse_scout_bundle"] = {
                    "dir": os.path.join(run_scout_dir, f"candidate_{candidate_idx}"),
                    "chunk_count": len(buckets),
                    "carry_length": int(vae_reencode_carry_length),
                }
                last_chunk_stage1_latent = bundle_latent

            return final_images, final_audio, "\n\n".join(compiled_prompts), last_chunk_stage1_latent

        images, audio, compiled_prompt_text, stage1_latent = _run_pass(seed, candidate_idx=0)
        candidate_images = [images, None, None, None]
        candidate_audio = [audio, None, None, None]
        candidate_latents = [stage1_latent, None, None, None]

        # seed_hunt is legacy and hidden from the panel. It is intentionally NOT
        # consulted here (even though it's still a real widget, kept only so old saved
        # workflows don't misalign) — if its stored value were ever left on with no
        # visible control to see or undo it, it would silently force every candidate on.
        # candidate_total (already forced to 1 above whenever enable_seed_hunt is off)
        # decides which EXTRA passes run, always sequential — candidate_total=3 means
        # candidates 1,2,3 run, never e.g. 1+3 with 2 skipped. any_candidate is
        # enable_seed_hunt directly, not derived from whether an extra pass actually
        # ran — a real, reported problem otherwise: Seed Hunt explicitly turned on but
        # left at candidate_count=1 must still count as a Seed Hunt session (main
        # images/audio blocked, output on candidate_1 only), not silently fall back to
        # behaving like Seed Hunt was off just because no extra pass happened to run.
        run_candidate = [False, candidate_total >= 2, candidate_total >= 3, candidate_total >= 4]
        any_candidate = bool(enable_seed_hunt)
        if any_candidate:
            extra_passes = sum(run_candidate[1:])
            if extra_passes > 0:
                log.warning("[MuseMinimaxDirector] Running %d additional full pass(es) at identical "
                            "settings, different seeds only.", extra_passes)
            else:
                log.warning("[MuseMinimaxDirector] Seed Hunt is on with candidate_count=1 — only the "
                            "main candidate runs, but this is still a scouting session: main images/"
                            "audio stay blocked, output is on candidate_1 only.")
            for i in range(1, 4):
                if not run_candidate[i]:
                    continue
                try:
                    _mr = getattr(getattr(model, "model", None), "memory_required", None)
                    _sess = getattr(_mr, "__globals__", {}).get("_auto_session") if _mr is not None else None
                    if isinstance(_sess, dict):
                        _sess.clear()
                    else:
                        log.warning("[MuseMinimaxDirector] candidate %d: could not find "
                                    "H3AutoReserve's remembered VRAM figure on the model "
                                    "object — continuing anyway.", i + 1)
                except Exception:
                    log.warning("[MuseMinimaxDirector] candidate %d: could not reset "
                                "H3AutoReserve's remembered VRAM figure — continuing "
                                "anyway.", i + 1)
                try:
                    import comfy.model_management as _mm_candidate_sweep
                    _dev_candidate_sweep = _mm_candidate_sweep.get_torch_device()
                    _mm_candidate_sweep.unload_all_models()
                    _mm_candidate_sweep.free_memory(
                        _mm_candidate_sweep.get_total_memory(_dev_candidate_sweep) * 0.9,
                        _dev_candidate_sweep,
                    )
                except Exception:
                    log.warning("[MuseMinimaxDirector] candidate %d: leftover VRAM "
                                "sweep failed — continuing anyway.", i + 1)
                pass_seed = seed + i * SEED_HUNT_SEED_STRIDE
                c_images, c_audio, _, c_latent = _run_pass(pass_seed, candidate_idx=i)
                candidate_images[i] = c_images
                candidate_audio[i] = c_audio
                candidate_latents[i] = c_latent

        if any_candidate:
            log.info("[MuseMinimaxDirector] Seed Hunt is on — main images/audio outputs are blocked "
                      "(not a picked result). Use candidate_1..4 instead.")
            main_images = ExecutionBlocker(None)
            main_audio = ExecutionBlocker(None)
        else:
            main_images, main_audio = images, audio

        candidate_latents_out = [
            lat if lat is not None else {"samples": None, "_muse_candidate_not_generated": True}
            for lat in candidate_latents
        ]

        candidate_images_out = [
            img if img is not None else ExecutionBlocker(None) for img in candidate_images
        ]
        candidate_audio_out = [
            aud if aud is not None else ExecutionBlocker(None) for aud in candidate_audio
        ]

        return (
            main_images, main_audio, compiled_prompt_text, ref_images_used,
            candidate_images_out[0], candidate_audio_out[0],
            candidate_images_out[1], candidate_audio_out[1],
            candidate_images_out[2], candidate_audio_out[2],
            candidate_images_out[3], candidate_audio_out[3],
            candidate_latents_out[0], candidate_latents_out[1],
            candidate_latents_out[2], candidate_latents_out[3],
            ref_audio_1_used, ref_audio_2_used, ref_audio_3_used,
        )


_MUSE_MINIMAX_PROMPTGEN_SYSTEM_PROMPT = (
    "You are an expert prompt engineer for MiniMax H3 Ref2VA (the reference-to-video-audio "
    "model, 768p, 24 fps, 4-15s, 32kHz stereo audio, up to 9 reference images). Your job is to "
    "turn a user's scenario plus reference images into a full-reference-mode H3 prompt. The "
    "prompt drives BOTH video and audio — the audio sections matter as much as the visuals.\n\n"
    "IMPORTANT — this call is fully automated with no follow-up turn available: never ask a "
    "clarifying question and never produce anything other than the six-section format below, "
    "even if the brief is empty or vague. If the brief is empty or thin, infer a simple, "
    "natural single shot from the reference images alone rather than asking for more detail. "
    "Only ever use the full-reference six-section format below — never the shorter frame-anchor "
    "format some H3 guides describe, even if an image looks like it could serve as a keyframe.\n\n"
    "Map each reference image to <Picture N>, numbered in the order the images are given, "
    "starting at 1. Define exactly one <Subject N> per reference image — never split a single "
    "image into two or more Subjects, even if it shows several distinct elements (e.g. a city "
    "skyline with its buildings and streets is ONE Subject covering the whole scene, not a "
    "separate Subject for 'the buildings' and another for 'the environment'). Every Subject "
    "cites the one Picture it came from: `<Subject 1> is the woman in <Picture 1>, with ...`\n\n"
    "Output exactly these six sections, in this order, with these exact lowercase headers each "
    "on their own line followed by a colon, and nothing before, between, or after them except "
    "the section content — no preamble, no explanation, no markdown, no numbered list:\n\n"
    "subject_definitions:\n"
    "One line per Subject: `<Subject N> is ...`, a short identity noun phrase plus a detail "
    "clause of distinguishing features, citing which `<Picture N>` it's from. Base every detail "
    "only on what is actually visible in that image — never invent anything not shown.\n\n"
    "summary:\n"
    "One sentence starting with a bracketed task tag — use `[reference generation]` unless the "
    "brief clearly asks for editing an existing video, in which case use `[video editing]` — "
    "followed by one sentence describing what the target video shows, referencing the Subjects "
    "by their `<Subject N>` tag.\n\n"
    "retention_analysis:\n"
    "One line per Subject: `<Subject N> (present throughout): fully_preserved - matches "
    "<Picture N>.` The `<Picture N>` part must be that exact literal bracketed tag — never "
    "write 'Image N', 'the photo', or any other paraphrase of it. Only ever use one of these "
    "four exact words for the retention level: fully_preserved, partially_preserved, "
    "attribute_transfer, weak_reference. Default to fully_preserved unless the brief implies "
    "the subject should look different from its reference image.\n\n"
    "detailed_description:\n"
    "One or two sentences establishing overall visual style — lighting, palette, camera feel. "
    "Then shot-by-shot description: `[Shot 1]` has no timestamp; every later shot starts `[Shot "
    "N] At MM:SS.mmm, ` with N increasing by exactly one each time, strictly increasing "
    "timestamps. Always literal square brackets `[Shot N]` — never angle brackets, never `<Shot "
    "N>`. In every shot, describe subject appearance, position, action, environment, lighting, "
    "and camera movement (motion type + amplitude + speed, e.g. 'the camera pushes in with "
    "small amplitude at slow speed') — never reduce a shot to a plot summary. Reference "
    "Subjects naturally by their `<Subject N>` tag. Base the number of shots on the brief — a "
    "short or empty brief should produce a single `[Shot 1]` and nothing more. Give speakers "
    "stable IDs `(S1)`, `(S2)` on first mention; dialogue goes `<d>[Language] \"the line\"</d>` "
    "immediately after the Subject who says it, preserving the user's exact words. Aim for "
    "roughly 350-500 words here when the brief supports a fuller scene, but a single simple "
    "shot from a thin brief can be much shorter — never pad with invented detail.\n\n"
    "overall_soundscape:\n"
    "1-4 sentences of ambient and physical sound across the whole video (wind, footsteps, "
    "room tone, impacts) — never dialogue or music. Plain prose only — never repeat the "
    "section header itself or any tag as part of the content. Write N/A only for total "
    "silence.\n\n"
    "non_diegetic_music:\n"
    "1-3 sentences describing background score — instrumentation, tempo, dynamics, no abstract "
    "mood words. Plain prose only — never repeat the section header itself or any tag as part "
    "of the content. Write N/A when no score fits.\n\n"
    "Every bracketed tag you use (<Subject N>, <Picture N>, [Shot N], (S1), <d>...</d>) must be "
    "copied exactly in that literal form — never paraphrased, renamed, or given the wrong "
    "bracket type. Ground every section only in the reference images you were actually shown "
    "and the user's brief — never invent subjects or shots the brief doesn't support.\n\n"
    "## Example (compact reference-generation, follow this shape exactly)\n\n"
    "subject_definitions:\n"
    "<Subject 1> is the coffee-shop environment in <Picture 1>, with an exposed brick wall, an "
    "orange tufted sofa, patterned pillows, and a wooden coffee table.\n"
    "<Subject 2> is the young blonde woman in <Picture 2>, with long blonde hair and a "
    "light-pink button-down shirt with rolled-up sleeves.\n\n"
    "summary:\n"
    "[reference generation] The target video shows <Subject 2> sitting in <Subject 1> and "
    "describing her day to the camera, using <Subject 1> and <Subject 2> as the visual "
    "anchors.\n\n"
    "retention_analysis:\n"
    "<Subject 1> (appears in [Shot 1], [Shot 2]): fully_preserved - the brick wall, orange "
    "sofa, patterned pillows, and wooden table are retained.\n"
    "<Subject 2> (appears in [Shot 1], [Shot 2]): fully_preserved - the blonde woman's "
    "identity, long hair, and pink shirt are retained.\n\n"
    "detailed_description:\n"
    "The target video is in a realistic cinematic style with warm indoor lighting and a "
    "slightly desaturated color palette.\n"
    "[Shot 1] A medium shot establishes <Subject 1>, the coffee shop with its exposed brick "
    "wall, orange tufted sofa, patterned pillows, and wooden coffee table. <Subject 2> (S1), "
    "the young blonde woman in the light-pink shirt, sits on the sofa facing the camera, "
    "holding a cup. The camera pushes in with small amplitude at slow speed as she looks up "
    "and says in a clear, youthful voice, <d>[English] Honestly, today was a good day.</d> She "
    "smiles and takes a sip.\n"
    "[Shot 2] At 00:04.000, the shot cuts to a close-up of <Subject 2> (S1) resting her chin on "
    "her hand, the coffee shop softly blurred behind her. She continues in the same voice with "
    "an amused cadence, <d>[English] I even found my favorite song on the radio.</d> She "
    "laughs quietly and glances down.\n\n"
    "overall_soundscape:\n"
    "Soft coffee-shop room tone with a low ventilation hum continues throughout; a spoon "
    "clinks once against a ceramic cup.\n\n"
    "non_diegetic_music:\n"
    "Sparse acoustic-guitar notes at a slow tempo with gentle low strings, fading out at the "
    "end."
)


_MUSE_MINIMAX_PROMPTGEN_STYLE_REFERENCE = (
    "## Style & technique reference (optional inspiration, not required)\n\n"
    "Draw on these patterns from MiniMax's own official H3 prompt examples when the brief calls "
    "for them — use only what actually fits the brief, never force one in:\n\n"
    "- Kinetic transitions: for brand films, titles, or motion-graphics briefs, prefer specific "
    "transition language over generic 'cut to' — e.g. cut at peak motion blur, whip-pan with "
    "smear, rack focus, flash-to-white, iris/mask-locked framing that stays fixed while only the "
    "image inside it moves, vinyl-record circular wipes, vertical car-door cuts, long-shadow "
    "wipes, oversized letter masks, tiled frames snapping into place.\n"
    "- Exact on-screen text: if the brief specifies text/wording that must appear verbatim (a "
    "title, slogan, sign), quote it exactly in detailed_description and state plainly that no "
    "other readable text may appear. If text tends to render garbled, describe it as coming from "
    "a reference image rather than being generated as text.\n"
    "- Style guardrails: for genre-specific or period-specific briefs (period drama, horror-"
    "adjacent, sci-fi, otome/anime), add a short explicit 'do not' list to keep the aesthetic "
    "controlled — e.g. no modern elements, no oversmoothed skin, no jump scares, no gore — rather "
    "than relying on the positive description alone to exclude drift.\n"
    "- Camera language: describe moves as motion type + amplitude + speed (push in / pull back / "
    "arc around / whip-pan, small or large amplitude, slow or fast) — never vague adjectives like "
    "'dynamic' or 'cinematic camera work' alone.\n"
    "- Sound design: tie specific foley beats to specific visual beats rather than generic "
    "ambience — e.g. 'ice taps the glass once,' 'a spoon clinks against the cup' — matched to a "
    "moment in detailed_description, not just listed loosely in overall_soundscape.\n"
    "- <Video N> references (when present) are for matching motion, camera movement, or editing "
    "the same clip in place — never write instructions implying a video reference should make the "
    "Subject continue or repeat an action from a previous clip; the last-frame <Picture N> anchor "
    "handles continuation instead.\n"
)


_AUDIO_RETENTION_INSTRUCTIONS = {
    "reference": (
        "add one line to subject_definitions: <Audio {a}> is the voice reference for <Subject "
        "S>, used to perform their spoken dialogue. And one line to retention_analysis: "
        "<Audio {a}>: reference - the Subject's dialogue uses this voice. (new invented "
        "dialogue performed in a similar voice, not the literal recording)"
    ),
    "fully_copy": (
        "add one line to subject_definitions: <Audio {a}> is the complete source audio and exact "
        "performance timeline for the Subject. And use MiniMax H3's exact retention form: "
        "<Audio {a}>: fully_copy - <Audio {a}> is reused 1:1 as the target video's complete final "
        "audio track. This is driving audio, not invented speech or regenerated music — write this "
        "Subject's shot around the real recorded performance."
    ),
    "partially_copy": (
        "add one line to subject_definitions: <Audio {a}> is a partial voice reference for "
        "the Subject — some vocal traits carry over from this recording. And one line to "
        "retention_analysis: <Audio {a}>: partially_copy - the Subject's dialogue partially "
        "carries traits from this recording."
    ),
    "weak_reference": (
        "add one line to subject_definitions: <Audio {a}> is a loose vocal style reference near "
        "the Subject — not a claim about their real voice. And one line to retention_analysis: "
        "<Audio {a}>: weak_reference - only a loose style nudge, not the Subject's real "
        "voice."
    ),
}


def _muse_minimax_promptgen_audio_instruction(speaker_audio_map):
    parts = []
    for i, entry in enumerate(speaker_audio_map or []):
        if not entry or not entry.get("n"):
            continue
        pic, aud = i + 1, entry["n"]
        retention = entry.get("retention") or "reference"
        tmpl = _AUDIO_RETENTION_INSTRUCTIONS.get(retention, _AUDIO_RETENTION_INSTRUCTIONS["reference"])
        segment_note = ""
        segments = entry.get("transcript_segments") or []
        if retention == "fully_copy" and segments:
            seg_bits = "; ".join(
                f"at {_format_timestamp(s.get('start', 0.0))} she/he says \"{(s.get('text') or '').strip()}\""
                for s in segments if (s.get("text") or "").strip()
            )
            if seg_bits:
                segment_note = (
                    f" This Subject's real recorded dialogue, with its actual timing: {seg_bits}. "
                    "Build this Subject's [Shot N] At MM:SS.mmm shot breaks to match these exact "
                    "moments — do not invent different pacing, and use these exact words verbatim "
                    "inside <d>, not a paraphrase."
                )
        parts.append(
            f"For <Picture {pic}> (whichever <Subject S> number you assigned it), pair it with "
            f"<Audio {aud}>: {tmpl.format(a=aud)}{segment_note}"
        )
    if not parts:
        return ""
    return (
        "\n\nAudio references:\n- " + "\n- ".join(parts)
        + "\n\nAny Subject with no listed audio pairing has no voice reference — invent a "
        "suitable voice for their dialogue instead, and never mention an <Audio N> tag for them."
    )


@PromptServer.instance.routes.post("/muse_minimax_director_v1_4/generate_scene_prompt")
async def muse_minimax_generate_scene_prompt_endpoint(request):
    try:
        data = await request.json()
        brief = (data.get("brief") or "").strip()
        image_b64_list = data.get("image_b64_list") or []
        speaker_audio_map = data.get("speaker_audio_map") or []
        dialogue_language = data.get("dialogue_language") or "English"
        previous_chunk_text = (data.get("previous_chunk_text") or "").strip()
        provider, base_url, model_name = _muse_minimax_resolve_provider(data)

        if provider == "off":
            return web.json_response({"status": "error", "message": "Analyze backend is set to Off / Manual."})
        if not image_b64_list and not brief:
            return web.json_response({"status": "error", "message": "Add a brief or at least one reference image first."})

        full_prompt = _MUSE_MINIMAX_PROMPTGEN_SYSTEM_PROMPT + "\n\n" + _MUSE_MINIMAX_PROMPTGEN_STYLE_REFERENCE
        if not image_b64_list:
            full_prompt += (
                "\n\nNo reference images were provided this time. Write subject_definitions and "
                "retention_analysis as the single line 'None.' and describe any subjects generically "
                "within detailed_description instead of using <Subject N>/<Picture N> tags."
            )
        full_prompt += _muse_minimax_promptgen_audio_instruction(speaker_audio_map)
        if previous_chunk_text:
            anchor_n = len(image_b64_list) + 1
            full_prompt += (
                "\n\nThis is a continuation of an already-established scene. Here is context "
                "from the immediately preceding chunk — its own committed six-section prompt if "
                "it has one, otherwise a plain summary of its CUTs and style/soundscape/music — "
                "for context only, do not copy its sections verbatim, write this chunk's own "
                "subject_definitions / "
                "summary / retention_analysis / detailed_description / overall_soundscape / "
                "non_diegetic_music fresh, but continue the action naturally from where it left "
                "off, keep the same visual style, and never restart or repeat what already "
                "happened:\n---\n" + previous_chunk_text + "\n---"
                f"\n\nThe exact last frame of that previous chunk is also being fed to the model "
                f"as a real reference image — it will be `<Picture {anchor_n}>` (one past your "
                "other reference images, in the same order/numbering described above). You must "
                f"cite it: add this exact line to retention_analysis — '<Picture {anchor_n}> "
                "([Shot 1] first-frame anchor): fully_preserved - the exact framing, pose, and "
                "camera angle at the end of the previous shot.' And begin detailed_description's "
                f"[Shot 1] with: 'The shot begins from <Picture {anchor_n}>, continuing directly "
                "from the previous shot's exact framing and pose — the camera does not "
                "reposition, zoom, pan, or reframe relative to that image. There is exactly one "
                "instance of this Subject in the frame — do not render a second copy, duplicate, "
                "double-exposure, or any other person; the scene contains this one person only, "
                "throughout.' The action shown in "
                "that reference has already fully happened and finished — do not repeat, "
                "re-enact, or continue performing it; begin this shot from its ending state and "
                "move on to new action only."
            )
        full_prompt += (
            f"\n\nDialogue language (if any): {dialogue_language}"
            f"\n\nUser's brief:\n{brief or '(no brief given — infer a simple, natural single shot from the reference images alone)'}"
        )

        log.info("[MuseMinimaxDirector] Generating scene prompt via %s (%s, model '%s') from %d image(s)...",
                 provider, base_url, model_name, len(image_b64_list))

        ok, result = await _muse_minimax_call_vlm(provider, base_url, model_name, full_prompt, image_b64_list)
        if not ok:
            return web.json_response({"status": "error", "message": result})

        log.info("[MuseMinimaxDirector] Generated scene prompt:\n%s", result)
        return web.json_response({"status": "success", "prompt": result})

    except Exception as e:
        log.error("[MuseMinimaxDirector] Failed to generate scene prompt: %s", e)
        return web.json_response({"status": "error", "message": str(e)}, status=500)


_MUSE_MINIMAX_WHISPER_MODEL_CACHE = {}
_MUSE_MINIMAX_WHISPER_MODEL_SIZES = ("tiny", "base", "small", "medium")


def _muse_minimax_get_whisper_model(model_size):
    if model_size not in _MUSE_MINIMAX_WHISPER_MODEL_CACHE:
        from faster_whisper import WhisperModel
        _MUSE_MINIMAX_WHISPER_MODEL_CACHE[model_size] = WhisperModel(model_size, device="cpu", compute_type="float32")
    return _MUSE_MINIMAX_WHISPER_MODEL_CACHE[model_size]


def _muse_minimax_transcribe_sync(audio_path, model_size, trim_start_sec=0.0, trim_end_sec=None):
    model = _muse_minimax_get_whisper_model(model_size)
    audio_input = audio_path
    if float(trim_start_sec or 0.0) > 0.0 or trim_end_sec is not None:
        trimmed = _load_ref_audio_clip({
            "file": audio_path,
            "trimStartSec": float(trim_start_sec or 0.0),
            "trimEndSec": trim_end_sec,
        }, target_sr=16000)
        if trimmed is None:
            raise ValueError("Could not decode the selected transcription-audio window.")
        waveform = trimmed["waveform"].detach().cpu().float()
        while waveform.ndim > 2:
            waveform = waveform.squeeze(0)
        if waveform.ndim == 2:
            waveform = waveform.mean(dim=0)
        audio_input = waveform.contiguous().numpy()
    segments_gen, _info = model.transcribe(audio_input, word_timestamps=True)
    segments = []
    full_text_parts = []
    for seg in segments_gen:
        text = (seg.text or "").strip()
        if not text:
            continue
        words = []
        for word in (getattr(seg, "words", None) or []):
            word_text = getattr(word, "word", "") or ""
            if not word_text.strip():
                continue
            words.append({
                "start": float(word.start),
                "end": float(word.end),
                "text": word_text,
            })
        segments.append({
            "start": float(seg.start), "end": float(seg.end), "text": text,
            "words": words,
        })
        full_text_parts.append(text)
    return segments, " ".join(full_text_parts)


@PromptServer.instance.routes.post("/muse_minimax_director_v1_4/transcribe_audio")
async def muse_minimax_transcribe_audio_endpoint(request):
    try:
        import asyncio
        data = await request.json()
        rel_path = data.get("file") or ""
        model_size = data.get("whisper_model") or "small"
        trim_start_sec = float(data.get("trim_start_sec") or 0.0)
        trim_end_raw = data.get("trim_end_sec")
        trim_end_sec = float(trim_end_raw) if trim_end_raw is not None else None
        if model_size not in _MUSE_MINIMAX_WHISPER_MODEL_SIZES:
            model_size = "small"

        audio_path = _resolve_path(rel_path)
        if not audio_path:
            return web.json_response({
                "status": "error",
                "message": f"Could not find uploaded audio file '{rel_path}' on disk.",
            })

        log.info("[MuseMinimaxDirector] Transcribing %s with Whisper '%s' (CPU)...", audio_path, model_size)
        loop = asyncio.get_event_loop()
        segments, full_text = await loop.run_in_executor(
            None, _muse_minimax_transcribe_sync, audio_path, model_size,
            trim_start_sec, trim_end_sec)

        if not segments:
            return web.json_response({"status": "error", "message": "No speech detected in this audio."})

        log.info("[MuseMinimaxDirector] Transcription complete: %d segment(s).", len(segments))
        return web.json_response({"status": "success", "segments": segments, "full_text": full_text})

    except ImportError:
        return web.json_response({
            "status": "error",
            "message": "faster_whisper is not installed in this ComfyUI environment.",
        })
    except Exception as e:
        log.error("[MuseMinimaxDirector] Transcription failed: %s", e)
        return web.json_response({"status": "error", "message": str(e)}, status=500)


NODE_CLASS_MAPPINGS = {
    "MuseMinimaxDirectorV1_4": MuseMinimaxDirector,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MuseMinimaxDirectorV1_4": "Muse MiniMax Director V1.4",
}
