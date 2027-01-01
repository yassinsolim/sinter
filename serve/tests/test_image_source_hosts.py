"""serve/engine/image_source.py: the hosts and folders an image request may name."""
import tempfile
import unittest
from pathlib import Path

from serve.engine.image_source import (
    IMAGE,
    ImageRefused,
    _local_failed,
    _refused,
    image_sources_of,
    is_public_address,
    parse_url_host,
    shown,
)


class ParseUrlHost(unittest.TestCase):
    def test_a_host_and_its_port(self):
        self.assertEqual(parse_url_host("Example.com:8080"), ("example.com", 8080))

    def test_the_default_port_is_none(self):
        self.assertEqual(parse_url_host("example.com"), ("example.com", None))

    def test_an_ipv6_address_is_canonical(self):
        self.assertEqual(parse_url_host("[::1]:80"), ("::1", 80))

    def test_a_wildcard_or_bad_port_is_refused(self):
        for text in (".example.com", "example.com:70000", "example.com:-1"):
            with self.assertRaises(ValueError):
                parse_url_host(text)


class ImageSources(unittest.TestCase):
    def test_dirs_must_exist(self):
        with self.assertRaises(ValueError) as ctx:
            image_sources_of(dirs=["/nonexistent/dir"])
        self.assertIn("not a directory", str(ctx.exception))

    def test_the_same_host_is_named_once(self):
        sources = image_sources_of(hosts=["a.com", "a.com", "b.org:81"])
        self.assertEqual(len(sources.url_hosts), 2)

    def test_remote_only_has_no_local_requests(self):
        sources = image_sources_of(remote_only=True)
        self.assertTrue(sources.remote_only)
        self.assertEqual(sources.why, "no-peer")


class Refusals(unittest.TestCase):
    def test_a_refusal_carries_its_log_line(self):
        sources = image_sources_of(hosts=["example.com"])
        refused = _refused(sources, "an URL image", "detail")
        self.assertIn("peer=", refused.log_line)
        self.assertIn("image source refused", str(refused))
        self.assertIn("no-peer", refused.log_line)

    def test_a_local_failure_names_the_source_for_the_client(self):
        sources = image_sources_of(dirs=["/tmp"])
        refused = _local_failed(sources, "cannot read", "/tmp/x.png", "gone")
        self.assertIn("/tmp/x.png", str(refused))
        self.assertNotIn("gone", refused.log_line)


class ShownText(unittest.TestCase):
    def test_a_long_peer_becomes_a_short_line(self):
        self.assertEqual(shown("x" * 500), repr("x" * 200))

    def test_newlines_cannot_escape_the_log(self):
        self.assertNotIn("\n", shown("bad\nline"))

    def test_an_image_kind_counts_its_bytes(self):
        self.assertGreater(IMAGE.max_bytes, 1 << 20)


class PublicAddresses(unittest.TestCase):
    def test_a_loopback_is_not_public(self):
        self.assertFalse(is_public_address("127.0.0.1"))
        self.assertFalse(is_public_address("::1"))

    def test_a_real_address_is_public(self):
        self.assertTrue(is_public_address("9.9.9.9"))

    def test_not_an_address_at_all(self):
        self.assertFalse(is_public_address("example.com"))


if __name__ == "__main__":
    unittest.main()
