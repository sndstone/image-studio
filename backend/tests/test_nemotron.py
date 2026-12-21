"""Regression coverage for the shared Nemotron generator and image-token format."""

from contextlib import contextmanager
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx
from PIL import Image

import nemotron
import catalog
import downloads


class NemotronTests(unittest.TestCase):
    def test_block_preview_updates_each_image_independently_before_a_row_is_complete(self):
        preview = nemotron.BlockPreview(2, 64, 256)
        red, blue = (220, 0, 0), (0, 0, 220)

        def decode(_, grids):
            [(codes, (rows, columns))] = grids
            return [Image.new("RGB", (columns * 16, rows * 16), red if codes[0] == 1 else blue)]

        with patch.object(nemotron, "decode_grids", side_effect=decode) as render:
            jpeg, flushed = preview.render(None, [[1], []])
            self.assertEqual(flushed, (1, 0))
            with Image.open(io.BytesIO(jpeg)) as image:
                self.assertGreater(image.getpixel((8, 8))[0], 200)
                self.assertLess(image.getpixel((32, 8))[0], 100)
                self.assertLess(image.getpixel((96, 8))[2], 100)
            grids = [[1] * 64, [2] * 64]
            jpeg, flushed = preview.render(None, grids)
            self.assertEqual(flushed, (1, 24))
            jpeg, flushed = preview.render(None, grids)
            self.assertEqual(flushed, (24, 24))
            with Image.open(io.BytesIO(jpeg)) as image:
                self.assertGreater(image.getpixel((32, 8))[0], 200)
                self.assertGreater(image.getpixel((96, 8))[2], 200)
                self.assertLess(image.getpixel((32, 240))[0], 100)
            self.assertEqual([call.args[1][0][1] for call in render.call_args_list], [(1, 1), (8, 4), (8, 4)])

    def test_block_preview_paints_partial_next_row_at_its_original_position(self):
        preview = nemotron.BlockPreview(1, 64, 64)
        red, blue = (220, 0, 0), (0, 0, 220)

        def decode(_, grids):
            [(codes, (rows, columns))] = grids
            image = Image.new("RGB", (columns * 16, rows * 16))
            for index, code in enumerate(codes):
                row, column = divmod(index, columns)
                image.paste(red if code == 1 else blue, (column * 16, row * 16, (column + 1) * 16, (row + 1) * 16))
            return [image]

        with patch.object(nemotron, "decode_grids", side_effect=decode):
            preview.render(None, [[1] * 4])
            jpeg, flushed = preview.render(None, [[1, 1, 1, 1, 2, 2]])
        self.assertEqual(flushed, (6,))
        with Image.open(io.BytesIO(jpeg)) as image:
            self.assertGreater(image.getpixel((24, 8))[0], 200)
            self.assertGreater(image.getpixel((24, 24))[2], 200)
            self.assertLess(image.getpixel((40, 24))[2], 100)

    def test_existing_runtime_is_used_offline(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            launcher = directory / f"llama-{nemotron.BUILD}" / "llama-server"
            launcher.parent.mkdir()
            launcher.touch()
            launcher.chmod(0o755)
            with patch.object(nemotron, "urlopen") as download:
                self.assertEqual(nemotron.runtime(directory, True, Mock()), launcher)
                download.assert_not_called()

    def test_complete_pinned_cache_is_recognized_without_a_manifest(self):
        source = catalog.get("nemotron-image-q4").sources[0]
        repo = source.repo
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(downloads, "HF_HUB_CACHE", temp), \
                 patch.object(downloads, "manifest", return_value=None):
                cached = downloads._repo_dir(repo) / "snapshots" / catalog.NEMOTRON_REVISIONS[repo]
                cached.mkdir(parents=True)
                self.assertFalse(downloads.source_progress(repo, source.patterns)[2])
                (cached / catalog.NEMOTRON_GGUF).write_bytes(b"weights")
                self.assertTrue(downloads.source_progress(repo, source.patterns)[2])

    def test_shared_stream_routes_two_seeds_and_ignores_prompt_progress(self):
        response = (
            'data: {"prompt_progress":{"processed":4},"tokens":[-1],"stop":false}\n\n'
            'data: {"index":1,"tokens":[131072,131075],"stop":false}\n\n'
            'data: {"index":0,"tokens":[131072,131076],"stop":false}\n\n'
            'data: {"index":1,"tokens":[],"stop":true}\n\n'
            'data: {"index":0,"tokens":[],"stop":true}\n\n'
        )

        def handle(request):
            self.assertEqual(json.loads(request.content)["n_cmpl"], 2)
            return httpx.Response(200, text=response)

        transport = httpx.MockTransport(handle)
        client = httpx.Client(base_url="http://127.0.0.1", transport=transport)
        streams = [[], []]
        with patch.object(nemotron.httpx, "Client", return_value=client):
            results = nemotron._sample_wave("http://127.0.0.1", {}, [1], "", 3, 42, streams)
        self.assertEqual([tokens for tokens, _ in results], [[131072, 131076], [131072, 131075]])

    def test_larger_job_uses_shared_prompt_waves_and_keeps_seed_order(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = [1, 2]
        tokenizer.encode.return_value = [3]
        ready = Mock()
        lifecycle = []

        @contextmanager
        def generator(executable, weights, slots, context, check_cancel, *, low_memory):
            lifecycle.append(("start", slots))
            try:
                yield "local", {}
            finally:
                lifecycle.append(("stop", slots))

        def sample(url, headers, prompt, grammar, budget, seed, streams):
            lifecycle.append((seed, len(streams)))
            return [([seed + i], 1.0) for i in range(len(streams))]

        progress = Mock()
        with patch.object(nemotron, "PARALLEL_IMAGES", 2), \
             patch.object(nemotron, "_generator", generator), patch.object(nemotron, "_sample_wave", sample):
            results = nemotron.sample_batch("server", "weights", tokenizer, "snow", 32, 16, [41, 42, 43],
                                            Mock(), ready, progress)
        self.assertEqual(lifecycle, [("start", 2), (41, 2), (43, 1), ("stop", 2)])
        self.assertEqual(results, [([41], 1.0), ([42], 1.0), ([43], 1.0)])
        ready.assert_called_once_with(2)
        self.assertEqual(progress.call_args.args, (18, 18))

    def test_cancel_returns_the_waves_that_finished(self):
        class Stop(Exception):
            pass

        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = [1]
        tokenizer.encode.return_value = [2]

        @contextmanager
        def generator(*args, **kwargs):
            yield "local", {}

        def sample(url, headers, prompt, grammar, budget, seed, streams):
            return [([seed + i], 1.0) for i in range(len(streams))]

        def run(cancel_at):
            progress = Mock()

            def check():  # cancelled once this many of the four images are done
                done, total = progress.call_args.args if progress.call_args else (0, 1)
                if done * 4 >= cancel_at * total:
                    raise Stop

            return nemotron.sample_batch("server", "weights", tokenizer, "snow", 32, 16, [41, 42, 43, 44],
                                         check, Mock(), progress, cancelled=Stop)

        with patch.object(nemotron, "PARALLEL_IMAGES", 2), patch.object(nemotron, "_generator", generator), \
             patch.object(nemotron, "_sample_wave", sample):
            self.assertEqual([tokens for tokens, _ in run(cancel_at=2)], [[41], [42]])
            with self.assertRaises(Stop):
                run(cancel_at=0)

    def test_preview_ignores_trailing_partial_row(self):
        tokens = [nemotron.IMAGE_START, 3, nemotron.ROW, nemotron.FIRST_CODE,
                  nemotron.LAST_CODE, nemotron.ROW, nemotron.FIRST_CODE]
        self.assertEqual(nemotron.preview_grid(tokens, 32, 32), ([0, 196559], (1, 2)))
        self.assertEqual(nemotron.preview_codes(tokens, 32, 32), [0, 196559, 0])
        self.assertIsNone(nemotron.preview_grid(tokens[:4], 32, 32))

    def test_validate_grid_before_passing_codes_to_decoder(self):
        valid = [nemotron.IMAGE_START, 3, nemotron.ROW, nemotron.FIRST_CODE,
                 nemotron.LAST_CODE, nemotron.IMAGE_END]
        self.assertEqual(nemotron._codes(valid, 32, 16), [0, 196559])
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            nemotron._codes(valid[:-1], 32, 16)
        with self.assertRaisesRegex(RuntimeError, "invalid image row"):
            nemotron._codes([*valid[:4], nemotron.ROW, valid[-1]], 32, 16)

    def test_cancellation_stops_generator_before_waiting_for_workers(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = [1]
        tokenizer.encode.return_value = [2]
        server_stopped = threading.Event()
        worker_started = threading.Event()
        observed_stop = []

        @contextmanager
        def generator(*args, **kwargs):
            try:
                yield "local", {}
            finally:
                server_stopped.set()

        def sample(*args):
            worker_started.set()
            observed_stop.append(server_stopped.wait(timeout=3))

        def cancel():
            if worker_started.is_set():
                raise InterruptedError("Cancelled")

        with patch.object(nemotron, "_generator", generator), patch.object(nemotron, "_sample_wave", sample):
            with self.assertRaisesRegex(InterruptedError, "Cancelled"):
                nemotron.sample_batch("server", "weights", tokenizer, "snow", 32, 16, [41, 42],
                                      cancel, Mock(), Mock())
        self.assertTrue(server_stopped.is_set())
        self.assertTrue(observed_stop and all(observed_stop))


class DecoderLoadingTests(unittest.TestCase):
    """load_decoder reads only the decode path from the checkpoint and keeps its exact weights."""

    @staticmethod
    def _tiny_model_class():
        from torch import nn

        class Decoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([nn.Linear(3, 3)])
                self.distill_mlp = nn.Linear(3, 5)

        class Quantize(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(7, 2)

        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Linear(3, 3)
                self.quant_embed = nn.Linear(3, 2)
                self.decoder = Decoder()
                self.quantize = Quantize()
                self.post_quant_embed = nn.Linear(2, 3)

        return Tiny

    def _load(self, drop=None):
        from safetensors.torch import save_file

        tiny = self._tiny_model_class()
        weights = {name: tensor.clone() for name, tensor in tiny().state_dict().items()}
        if drop:
            del weights[drop]
        with tempfile.TemporaryDirectory() as temp:
            save_file(weights, str(Path(temp) / "model.safetensors"))
            # A stand-in module keeps this test independent of the real transformers import.
            fake = SimpleNamespace(AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **k: object()),
                                   AutoModel=SimpleNamespace(from_config=lambda *a, **k: tiny()))
            # Swap only this key: patch.dict would also drop torch modules imported lazily meanwhile.
            original = sys.modules.get("transformers")
            sys.modules["transformers"] = fake
            try:
                return nemotron.load_decoder(temp), weights
            finally:
                if original is None:
                    del sys.modules["transformers"]
                else:
                    sys.modules["transformers"] = original

    def test_only_decode_weights_are_loaded_exactly(self):
        import torch

        model, weights = self._load()
        self.assertFalse(hasattr(model, "encoder") or hasattr(model, "quant_embed"))
        self.assertFalse(hasattr(model.decoder, "distill_mlp"))
        self.assertFalse(model.training)
        state = model.state_dict()
        self.assertEqual(set(state), {name for name in weights
                                      if not name.startswith(nemotron._UNUSED_DECODER_PARTS)})
        for name, tensor in state.items():
            self.assertFalse(tensor.is_meta, name)
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertTrue(torch.equal(tensor, weights[name]), name)

    def test_missing_decode_weight_fails_instead_of_loading_random_values(self):
        with self.assertRaises(RuntimeError):
            self._load(drop="decoder.blocks.0.weight")
