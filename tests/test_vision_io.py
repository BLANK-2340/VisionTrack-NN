import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from vision_baseline import (TinyConvNet, dumps_model, load_model, loads_model,
                             save_model, save_model_atomic)
from vision_baseline.atomic_file import atomic_write_bytes
from vision_baseline.infer import predict_file
from vision_baseline.pgm import loads_pgm


class CheckpointTests(unittest.TestCase):
    @staticmethod
    def with_metadata(encoded, text):
        # Independent wire fixture: replace metadata and recompute a VALID
        # checksum, so rejection cannot be attributed to checksum corruption.
        old_size = struct.unpack_from("<I", encoded, 8)[0]
        replacement = text.encode("ascii")
        body = encoded[:8] + struct.pack("<I", len(replacement)) + replacement + encoded[12+old_size:-32]
        return body + hashlib.sha256(body).digest()

    def test_strict_metadata_version_type(self):
        encoded = dumps_model(TinyConvNet(seed=19))
        size = struct.unpack_from("<I", encoded, 8)[0]
        original = json.loads(encoded[12:12+size])
        for version in (True, False, 1.0, "1", None, [], {}):
            changed = dict(original, version=version)
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    loads_model(self.with_metadata(encoded, json.dumps(changed)))

    def test_duplicate_unknown_and_nonfinite_metadata(self):
        encoded = dumps_model(TinyConvNet(seed=20))
        size = struct.unpack_from("<I", encoded, 8)[0]
        text = encoded[12:12+size].decode("ascii")
        cases = [text[:-1]+',"version":1}',
                 '{"version":99,'+text[1:],
                 text[:-1]+',"unrecognized":0}',
                 text[:-1]+',"unrecognized":NaN}',
                 text[:-1]+',"unrecognized":Infinity}',
                 text.replace('"dtype":"<f8"', '"dtype":"wrong","dtype":"<f8"'),
                 text.replace('"arrays":', '"arrays":[],"arrays":')]
        for replacement in cases:
            with self.subTest(replacement=replacement[:100]):
                malformed = self.with_metadata(encoded, replacement)
                self.assertEqual(hashlib.sha256(malformed[:-32]).digest(), malformed[-32:])
                with self.assertRaises(ValueError):
                    loads_model(malformed)

    def test_invalid_metadata_rejected_before_model_construction(self):
        from unittest import mock
        encoded = dumps_model(TinyConvNet(seed=21))
        # Deep JSON is bounded by metadata bytes, but can exceed parser recursion.
        deep = '{"nested":'+('['*1100)+'0'+(']'*1100)+'}'
        for text in (deep, '[]', 'null', '{"version":true}'):
            with self.subTest(prefix=text[:30]):
                with mock.patch("vision_baseline.checkpoint.TinyConvNet") as constructor:
                    with self.assertRaises(ValueError):
                        loads_model(self.with_metadata(encoded, text))
                    constructor.assert_not_called()

    def test_valid_metadata_formatting_and_exact_wire_compatibility(self):
        for channels, classes, seed in ((1, 2, 31), (3, 4, 32), (8, 3, 33)):
            model = TinyConvNet(channels=channels, classes=classes, seed=seed)
            model.bias[0] = -0.0
            encoded = dumps_model(model)
            size = struct.unpack_from("<I", encoded, 8)[0]
            metadata = json.loads(encoded[12:12+size])
            for key in metadata:
                missing = dict(metadata)
                del missing[key]
                with self.assertRaises(ValueError):
                    loads_model(self.with_metadata(encoded, json.dumps(missing)))
            # Whitespace and key ordering are legal; duplicate or extra fields
            # are not. Loading a legal noncanonical encoding reserializes exactly.
            reordered = dict(reversed(list(metadata.items())))
            restored = loads_model(self.with_metadata(encoded, json.dumps(reordered, indent=2)))
            self.assertEqual(dumps_model(restored), encoded)
            self.assertTrue(np.signbit(restored.bias[0]))
            for name, parameter in model.parameters().items():
                np.testing.assert_array_equal(restored.parameters()[name], parameter)
            images = np.random.default_rng(seed).random((3, 6, 7))
            np.testing.assert_array_equal(restored.predict(images), model.predict(images))

    def test_checkpoint_is_deterministic_and_exact(self):
        model = TinyConvNet(channels=4, classes=3, seed=23)
        first = dumps_model(model)
        self.assertEqual(first, dumps_model(model))
        restored = loads_model(first)
        for name, parameter in model.parameters().items():
            np.testing.assert_array_equal(restored.parameters()[name], parameter)
        images = np.random.default_rng(9).random((5, 8, 8))
        np.testing.assert_array_equal(restored.predict(images), model.predict(images))
        self.assertEqual(dumps_model(restored), first)

    def test_file_api_and_corruption_rejection(self):
        model = TinyConvNet(seed=4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.vtnn"
            save_model(model, path)
            loaded = load_model(path)
            np.testing.assert_array_equal(loaded.kernel, model.kernel)
        encoded = dumps_model(model)
        variants = [b"", b"wrong" + encoded[5:], encoded[:-1], encoded + b"x"]
        damaged = bytearray(encoded)
        damaged[-33] ^= 1
        variants.append(bytes(damaged))
        for value in variants:
            with self.subTest(size=len(value)):
                with self.assertRaises(ValueError):
                    loads_model(value)

    def test_atomic_checkpoint_publish_and_failure_safety(self):
        first = TinyConvNet(seed=4)
        replacement = TinyConvNet(seed=9)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.vtnn"
            temporary = Path(str(path) + ".tmp")
            save_model_atomic(first, path)
            self.assertEqual(path.read_bytes(), dumps_model(first))
            self.assertFalse(temporary.exists())

            save_model_atomic(replacement, path)
            published = dumps_model(replacement)
            self.assertEqual(path.read_bytes(), published)

            invalid = TinyConvNet(seed=2)
            invalid.bias[0] = np.nan
            with self.assertRaises(ValueError):
                save_model_atomic(invalid, path)
            self.assertEqual(path.read_bytes(), published)
            self.assertFalse(temporary.exists())

            def fail_replace(_source, _destination):
                raise OSError("injected replacement failure")

            with self.assertRaisesRegex(OSError, "injected replacement failure"):
                atomic_write_bytes(path, dumps_model(first), _replace=fail_replace)
            self.assertEqual(path.read_bytes(), published)
            self.assertFalse(temporary.exists())

            temporary.write_bytes(b"owned by another writer")
            with self.assertRaises(FileExistsError):
                save_model_atomic(first, path)
            self.assertEqual(path.read_bytes(), published)
            self.assertEqual(temporary.read_bytes(), b"owned by another writer")

    def test_metadata_and_nonfinite_values_are_rejected(self):
        model = TinyConvNet(seed=1)
        model.bias[0] = np.nan
        with self.assertRaises(ValueError):
            dumps_model(model)
        model.bias[0] = 0.0
        encoded = dumps_model(model)
        metadata_size = struct.unpack_from("<I", encoded, 8)[0]
        start, end = 12, 12 + metadata_size
        metadata = json.loads(encoded[start:end])
        variants = []
        metadata["version"] = 99
        variants.append(metadata)
        oversized = json.loads(encoded[start:end])
        oversized["arrays"][0][1] = [10**12, 3, 3]
        variants.append(oversized)
        for variant in variants:
            replacement = json.dumps(variant, sort_keys=True, separators=(",", ":")).encode("ascii")
            body = encoded[:8] + struct.pack("<I", len(replacement)) + replacement + encoded[end:-32]
            invalid = body + hashlib.sha256(body).digest()
            with self.assertRaises(ValueError):
                loads_model(invalid)


class PgmTests(unittest.TestCase):
    def test_ascii_binary_and_sixteen_bit_pgm(self):
        ascii_image = loads_pgm(b"P2\n# example\n3 2\n15\n0 3 6 9 12 15\n")
        np.testing.assert_allclose(ascii_image, np.array([[0, .2, .4], [.6, .8, 1.0]]))
        binary = loads_pgm(b"P5\n3 1\n255\n" + bytes([0, 127, 255]))
        np.testing.assert_allclose(binary, np.array([[0, 127 / 255, 1.0]]))
        sixteen = loads_pgm(b"P5\n2 1\n1023\n" + bytes([0, 0, 3, 255]))
        np.testing.assert_allclose(sixteen, np.array([[0, 1.0]]))

    def test_malformed_pgm_is_rejected(self):
        invalid = [
            b"", b"P6\n1 1\n255\n\x00", b"P2\n0 1\n1\n0\n",
            b"P2\n1 1\n0\n0\n", b"P2\n1 1\n1\n2\n",
            b"P2\n1 1\n1\n0 1\n", b"P5\n2 1\n255\n\x00",
            b"P5\n1 1\n255\n\x00\x01",
        ]
        for value in invalid:
            with self.subTest(value=value[:16]):
                with self.assertRaises(ValueError):
                    loads_pgm(value)

    def test_checkpoint_to_pgm_inference_path(self):
        model = TinyConvNet(seed=7)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.vtnn"
            image = root / "image.pgm"
            save_model(model, checkpoint)
            image.write_bytes(b"P2\n4 3\n1\n0 0 1 0 0 0 1 0 0 0 1 0\n")
            prediction, shape = predict_file(checkpoint, image)
            self.assertIn(prediction, range(3))
            self.assertEqual(shape, (3, 4))


if __name__ == "__main__":
    unittest.main()
