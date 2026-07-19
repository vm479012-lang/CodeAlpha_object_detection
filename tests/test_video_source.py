import os
import tempfile
import unittest

from traffic_tracker import resolve_source_kind


class ResolveSourceKindTests(unittest.TestCase):
    def test_webcam_index(self):
        self.assertEqual(resolve_source_kind("0"), "webcam")
        self.assertEqual(resolve_source_kind("1"), "webcam")

    def test_local_path(self):
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as handle:
            handle.write(b"fake")
            temp_path = handle.name

        try:
            self.assertEqual(resolve_source_kind(temp_path), "file")
        finally:
            os.remove(temp_path)

    def test_youtube_url(self):
        self.assertEqual(
            resolve_source_kind("https://www.youtube.com/watch?v=eO19UTm93GQ"),
            "url",
        )


if __name__ == "__main__":
    unittest.main()
