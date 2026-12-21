"""One llama.cpp process for a Nemotron job, followed by local L24SQ image decoding."""

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tarfile
import tempfile
import threading
import time
from urllib.request import urlopen

import httpx

from core import total_memory

log = logging.getLogger(__name__)

BUILD = "b12931"
ARCHIVE = f"llama-{BUILD}-bin-macos-arm64.tar.gz"
ARCHIVE_SHA256 = "7895967b0e1389f6e7b00c6e1cd4104adee1824a4b7f752e89a8e90656684696"
PARALLEL_IMAGES = 6
FULL_BATCH_MEMORY = 24 * 1024**3
CONTEXT_PER_IMAGE = 6144
PATCH_SIZE = 16
IMAGE_START, IMAGE_END, ROW = 131072, 131073, 131074
FIRST_CODE, LAST_CODE = 131075, 327634
SYSTEM_PROMPT = (
    "Generate an image matching the requested resolution by detailing the color, "
    "quantity, text, shape, size, texture, spatial relationships of the objects and background."
)

_process_lock = threading.Lock()
_process = None


def runtime(folder: Path, offline: bool, check_cancel) -> Path:
    version = folder / f"llama-{BUILD}"
    executable = version / "llama-server"
    if os.access(executable, os.X_OK):
        return executable
    if offline:
        raise RuntimeError("The Nemotron runtime needs a one-time download. Turn off Offline mode for the first run.")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="install-", dir=folder) as temp:
        staging = Path(temp)
        archive = staging / ARCHIVE
        url = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/{ARCHIVE}"
        digest = hashlib.sha256()
        with urlopen(url, timeout=15) as response, archive.open("wb") as file:
            while chunk := response.read(1024 * 1024):
                check_cancel()
                file.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != ARCHIVE_SHA256:
            raise RuntimeError("The llama.cpp runtime download failed its checksum.")
        with tarfile.open(archive, "r:gz") as package:
            package.extractall(staging, filter="data")
        if not os.access(staging / version.name / executable.name, os.X_OK):
            raise RuntimeError("The Nemotron runtime did not contain an executable llama-server.")
        check_cancel()
        try:
            (staging / version.name).rename(version)
        except OSError:
            if not os.access(executable, os.X_OK):
                raise
    return executable


def _stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)


def stop_active():
    """Called if the macOS app that owns the Python server exits."""
    with _process_lock:
        if _process is not None:
            _stop(_process)


@contextmanager
def _generator(executable, weights, slots, context, check_cancel, *, low_memory=False):
    global _process
    full_batch = (total_memory() or 0) >= FULL_BATCH_MEMORY
    # On the M5 Pro, this placement beat the 16-layer CPU split and stayed within Metal's budget.
    cpu_moe = (6 if slots > 1 else 8) if full_batch else 16
    memory_options = ["--load-mode", "mmap", "--no-repack"] if low_memory else []
    if low_memory:
        cpu_moe = 24
    threads = ["-t", str(min(8, os.cpu_count() or 8))] if full_batch else []
    # On Metal, 16-token microbatches avoid a large temporary prompt buffer while
    # still fitting one image token from every slot in a continuous decode batch.
    prefill_batch = "16" if low_memory or not full_batch else "64"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="image-studio-nemotron-") as temp:
        token = secrets.token_urlsafe(32)
        key = Path(temp) / "key"
        key.write_text(token + "\n")
        env = {name: value for name, value in os.environ.items()
               if not name.startswith(("LLAMA_ARG_", "IMAGE_STUDIO_")) and name != "HF_TOKEN"}
        with tempfile.TemporaryFile() as output:
            with _process_lock:
                _process = process = subprocess.Popen(
                    [str(executable), "-m", str(weights), "--host", "127.0.0.1", "--port", str(port),
                     "--api-key-file", str(key), "--no-webui", "-ngl", "99", "--n-cpu-moe", str(cpu_moe),
                     "-c", str(context * slots), "-np", str(slots), "-b", prefill_batch, "-ub", prefill_batch,
                     "--cont-batching", "--cache-ram", "0", "--fit", "off", "--no-context-shift",
                     *memory_options, *threads],
                    env=env, stdout=output, stderr=subprocess.STDOUT,
                )
            try:
                url = f"http://127.0.0.1:{port}"
                headers = {"Authorization": f"Bearer {token}"}
                with httpx.Client(base_url=url, headers=headers, trust_env=False, timeout=1) as client:
                    deadline = time.monotonic() + 180
                    while time.monotonic() < deadline:
                        check_cancel()
                        if process.poll() is not None:
                            output.seek(0, os.SEEK_END)
                            output.seek(max(0, output.tell() - 1500))
                            detail = output.read().decode(errors="replace").strip()
                            raise RuntimeError(f"llama.cpp exited during startup. {detail}")
                        try:
                            if client.get("/health").is_success:
                                break
                        except httpx.TransportError:
                            pass
                        time.sleep(0.2)
                    else:
                        raise RuntimeError("llama.cpp did not finish loading Nemotron within three minutes.")
                yield url, headers
            finally:
                with _process_lock:
                    _stop(process)
                    _process = None


def _prepare(tokenizer, prompt, width, height):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Generate a {width}x{height} image.\n\n{prompt}"},
    ]
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                        enable_thinking=False, return_tensors=None)
    if not isinstance(ids, list):
        ids = ids["input_ids"]
    columns, rows = width // PATCH_SIZE, height // PATCH_SIZE
    header = tokenizer.encode(f"height={height} width={width}", add_special_tokens=False)
    prefix = " ".join(f"<[{token}]>" for token in [IMAGE_START, *header])
    grammar = (
        f"root ::= {prefix} row{{{rows}}} <[{IMAGE_END}]>\n"
        f"row ::= <[{ROW}]> code{{{columns}}}\n"
        f"code ::= <[{FIRST_CODE}-{LAST_CODE}]>\n"
    )
    budget = len(header) + rows * (columns + 1) + 2
    if len(ids) + budget + 1 > CONTEXT_PER_IMAGE:
        raise RuntimeError("The prompt is too long for this Nemotron image size. Shorten it and try again.")
    return ids, grammar, budget


def _sample_wave(url, headers, prompt, grammar, budget, seed, streams):
    """llama.cpp evaluates the prompt once, then starts all seeded children together."""
    started = time.monotonic()
    body = {
        "prompt": prompt, "grammar": grammar, "n_predict": budget, "n_cmpl": len(streams),
        "temperature": 0.9, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "typical_p": 1.0,
        "repeat_penalty": 1.0, "seed": seed, "return_tokens": True,
        "cache_prompt": False, "stream": True, "return_progress": True,
    }
    results = [None] * len(streams)
    try:
        with httpx.Client(base_url=url, headers=headers, trust_env=False,
                          timeout=httpx.Timeout(45, connect=3)) as client:
            with client.stream("POST", "/completion", json=body) as response:
                if not response.is_success:
                    detail = response.read().decode(errors="replace")[:400]
                    raise RuntimeError(f"llama.cpp refused the image request: {detail}")
                for line in response.iter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    chunk = json.loads(line[6:])
                    if chunk.get("error"):
                        raise RuntimeError(str(chunk["error"]))
                    if "prompt_progress" in chunk:
                        continue
                    index = chunk.get("index", 0)
                    if not isinstance(index, int) or not 0 <= index < len(streams):
                        raise RuntimeError("llama.cpp returned an unexpected batch index.")
                    streams[index].extend(chunk.get("tokens") or [])
                    if chunk.get("stop"):
                        seconds = time.monotonic() - started
                        log.info("Nemotron seed %s generated %d tokens in %.1f seconds",
                                 seed + index, len(streams[index]), seconds)
                        results[index] = (streams[index], seconds)
                        if all(result is not None for result in results):
                            break
    except Exception as error:
        return [result if result is not None else error for result in results]
    incomplete = RuntimeError("llama.cpp ended the stream before all images finished.")
    return [result if result is not None else incomplete for result in results]


def slots_for(images):
    """How many images are generated together."""
    return min(PARALLEL_IMAGES if (total_memory() or 0) >= FULL_BATCH_MEMORY else 2, images)


def sample_batch(executable, weights, tokenizer, prompt, width, height, seeds, check_cancel,
                 on_ready, on_progress, on_preview=None, *, low_memory=False, cancelled=()):
    """Return one sample or exception per seed, in request order. `cancelled` is what check_cancel raises: when it
    does after some waves finished, those samples are returned (fewer than seeds) instead of being thrown away."""
    ids, grammar, budget = _prepare(tokenizer, prompt, width, height)
    slots = slots_for(len(seeds))
    context = ((len(ids) + budget + 1 + 255) // 256) * 256
    results = []
    total = budget * len(seeds)
    # The server must shut down before the executor joins a worker blocked on its event stream.
    try:
        with ThreadPoolExecutor(max_workers=1) as pool, \
             _generator(executable, weights, slots, context, check_cancel, low_memory=low_memory) as endpoint:
            on_ready(slots)
            while len(results) < len(seeds):
                check_cancel()
                first = len(results)
                # UINT32_MAX means "random seed" to llama.cpp. Split a wave across a seed rollover.
                count = min(slots, len(seeds) - first, (2**32 - 1) - seeds[first])
                streams = [[] for _ in range(count)]
                job = pool.submit(_sample_wave, *endpoint, ids, grammar, budget, seeds[first], streams)
                while not job.done():
                    check_cancel()
                    done = budget * first + sum(min(len(tokens), budget) for tokens in streams)
                    on_progress(done, total)
                    if on_preview is not None:
                        on_preview(first, streams)
                    wait([job], timeout=0.2)
                results.extend(job.result())
                on_progress(budget * len(results), total)
    except cancelled:
        if not results:
            raise
    return results


def _codes(tokens, width, height):
    columns, rows = width // PATCH_SIZE, height // PATCH_SIZE
    try:
        start = tokens.index(IMAGE_START)
        end = tokens.index(IMAGE_END, start + 1)
        first = tokens.index(ROW, start + 1, end)
    except ValueError as error:
        raise RuntimeError("Nemotron returned an incomplete image token stream.") from error
    if end - first != rows * (columns + 1):
        raise RuntimeError("Nemotron returned an image grid of the wrong size.")
    codes = []
    for index in range(first, end, columns + 1):
        row = tokens[index + 1:index + 1 + columns]
        if tokens[index] != ROW or any(not FIRST_CODE <= token <= LAST_CODE for token in row):
            raise RuntimeError("Nemotron returned an invalid image row.")
        codes.extend(token - FIRST_CODE for token in row)
    return codes


def prepare_tokenizer(path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=True)


# Image Studio only reconstructs image tokens. These checkpoint parts belong to the
# image encoder or to a distillation head that decoder.forward never calls, so
# loading them would roughly double the decoder's memory for nothing.
_UNUSED_DECODER_PARTS = ("encoder.", "quant_embed.", "decoder.distill_mlp.")


def load_decoder(path):
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    # Build the module tree without allocating weights, then drop the unused parts.
    with torch.device("meta"):
        model = AutoModel.from_config(config, trust_remote_code=True, dtype=torch.float32)
    del model.encoder
    del model.quant_embed
    if hasattr(model.decoder, "distill_mlp"):
        del model.decoder.distill_mlp
    # Read only the remaining tensors from the memory-mapped checkpoint. strict=True
    # fails loudly if the pinned checkpoint and the remote model code ever disagree.
    state = {}
    with safe_open(str(Path(path) / "model.safetensors"), framework="pt", device="cpu") as weights:
        for name in weights.keys():
            if not name.startswith(_UNUSED_DECODER_PARTS):
                state[name] = weights.get_tensor(name).to(torch.float32)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    if any(tensor.is_meta for tensor in (*model.parameters(), *model.buffers())):
        raise RuntimeError("The Nemotron image decoder checkpoint is incomplete.")
    return model.eval()


def decode_grids(decoder, grids, *, device="cpu"):
    from PIL import Image
    import torch

    if not grids:
        return []
    with torch.inference_mode():
        shapes = [shape for _, shape in grids]
        if all(shape == shapes[0] for shape in shapes):
            batch = torch.tensor([codes for codes, _ in grids], dtype=torch.long, device=device)
            images = decoder.decode(indices=batch, grid_size=shapes[0])
        else:
            indices = [torch.tensor(codes, dtype=torch.long, device=device) for codes, _ in grids]
            images = decoder.pack_decode(indices_list=indices, grid_sizes=shapes)
        return [
            Image.fromarray(((image.float().clamp(-1, 1) + 1) * 127.5).round()
                            .to(device="cpu", dtype=torch.uint8).permute(1, 2, 0).numpy())
            for image in images
        ]


def decode_final(decoder, grids, *, low_memory=False):
    """Reconstruct the finished images together after the generator releases Metal."""
    import torch

    rows, columns = grids[0][1]
    # Keep temporary activation tensors bounded even for the 16-image queue limit.
    token_limit = 8192 if low_memory else 32768
    batch_size = max(1, token_limit // (rows * columns))

    def decode_on(device):
        return [
            image
            for start in range(0, len(grids), batch_size)
            for image in decode_grids(decoder, grids[start:start + batch_size], device=device)
        ]

    if torch.backends.mps.is_available():
        try:
            decoder.to("mps")
            return decode_on("mps")
        except RuntimeError:
            log.warning("Metal pixel decoding failed; retrying on CPU", exc_info=True)
            decoder.to("cpu")
            torch.mps.empty_cache()
    return decode_on("cpu")


def release_pixel_cache():
    import torch

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def image_grid(tokens, width, height):
    return _codes(tokens, width, height), (height // PATCH_SIZE, width // PATCH_SIZE)


def preview_codes(tokens, width, height):
    """Extract the consecutive image codes, including a partial last row."""
    columns = width // PATCH_SIZE
    try:
        start = tokens.index(ROW, tokens.index(IMAGE_START) + 1)
    except ValueError:
        return []
    codes = []
    for offset in range(start, min(len(tokens), start + (height // PATCH_SIZE) * (columns + 1)), columns + 1):
        if tokens[offset] != ROW:
            break
        for token in tokens[offset + 1:offset + 1 + columns]:
            if not FIRST_CODE <= token <= LAST_CODE:
                return codes
            codes.append(token - FIRST_CODE)
    return codes


def preview_grid(tokens, width, height):
    """Return only the full-width rows for the balanced preview."""
    columns = width // PATCH_SIZE
    codes = preview_codes(tokens, width, height)
    rows = len(codes) // columns
    return (codes[:rows * columns], (rows, columns)) if rows else None


def _preview_geometry(count, width, height):
    scale = min(1.0, 448 / max(width, height))
    panel_width, panel_height = max(1, round(width * scale)), max(1, round(height * scale))
    columns = 3 if count > 4 else min(2, count)
    rows = (count + columns - 1) // columns
    return panel_width, panel_height, columns, rows


def _preview_bytes(canvas):
    with io.BytesIO() as data:
        canvas.save(data, "JPEG", quality=78)
        return data.getvalue()


def preview_jpeg(decoder, grids, width, height):
    from PIL import Image

    panel_width, panel_height, columns, rows = _preview_geometry(len(grids), width, height)
    visible = [(index, grid) for index, grid in enumerate(grids) if grid is not None]
    decoded = decode_grids(decoder, [grid for _, grid in visible])
    with Image.new("RGB", (panel_width * columns, panel_height * rows), (30, 32, 36)) as canvas:
        for (index, _), image in zip(visible, decoded):
            with image, image.resize((panel_width, max(1, round(image.height * panel_height / height))),
                                     Image.Resampling.BILINEAR) as thumbnail:
                canvas.paste(thumbnail, (index % columns * panel_width, index // columns * panel_height))
        return _preview_bytes(canvas)


class BlockPreview:
    """Paint consecutive patches on a fixed-size canvas before their row is complete."""

    def __init__(self, count, width, height):
        from PIL import Image

        self.width, self.height, self.columns, rows = _preview_geometry(count, width, height)
        self.grid_rows = height // PATCH_SIZE
        self.grid_columns = width // PATCH_SIZE
        self.flushed = [0] * count
        self.next_image = 0
        self.canvas = Image.new("RGB", (self.width * self.columns, self.height * rows), (30, 32, 36))

    def _section(self, seen, available):
        columns = self.grid_columns
        row, column = divmod(seen, columns)
        full_rows, tail = divmod(available, columns)
        if row < full_rows:
            # Repaint an overlapping row as a continuous strip once the full width is available.
            top = max(0, row - 1)
            bottom = min(row + 6, full_rows)
            return (0, top, columns, bottom), (0, max(0, top - 2), columns, min(full_rows, bottom + 2)), bottom * columns

        left, right = max(0, column - 1), min(column + 16, tail)
        return (left, row, right, row + 1), (max(0, left - 2), max(0, row - 2),
                                             min(tail, right + 2), row + 1), row * columns + right

    def render(self, decoder, prefixes):
        from PIL import Image

        for offset in range(len(prefixes)):
            index = (self.next_image + offset) % len(prefixes)
            codes = prefixes[index]
            seen = self.flushed[index]
            if len(codes) <= seen:
                continue
            (left, top, right, bottom), (ctx_left, ctx_top, ctx_right, ctx_bottom), stop = self._section(seen, len(codes))
            section = []
            for row in range(ctx_top, ctx_bottom):
                start = row * self.grid_columns
                section.extend(codes[start + ctx_left:start + ctx_right])
            [image] = decode_grids(decoder, [(section, (ctx_bottom - ctx_top, ctx_right - ctx_left))])
            crop = tuple(offset * PATCH_SIZE for offset in
                         (left - ctx_left, top - ctx_top, right - ctx_left, bottom - ctx_top))
            left, right = (round(column * self.width / self.grid_columns) for column in (left, right))
            top, bottom = (round(row * self.height / self.grid_rows) for row in (top, bottom))
            with image, image.crop(crop) as tile, \
                    tile.resize((right - left, bottom - top), Image.Resampling.BILINEAR) as thumbnail:
                self.canvas.paste(thumbnail, (index % self.columns * self.width + left,
                                             index // self.columns * self.height + top))
            self.flushed[index] = stop
            self.next_image = (index + 1) % len(prefixes)
            break
        return _preview_bytes(self.canvas), tuple(self.flushed)
