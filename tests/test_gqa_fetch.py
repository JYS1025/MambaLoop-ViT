import io
import re
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts.fetch_gqa import RangeArchive, fetch_member


def archive_bytes():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("stored.bin", b"original image bytes" * 50)
        archive.writestr("deflated.bin", b"annotation" * 3000, compress_type=zipfile.ZIP_DEFLATED)
        with archive.open("zip64.bin", "w", force_zip64=True) as target:
            target.write(b"local ZIP64 extra field")
        archive.writestr("large.bin", b"parallel ranges" * 250000)
    return stream.getvalue()


@pytest.fixture
def range_server():
    data, requests = archive_bytes(), []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers["Range"])
            start, end = map(int, match.groups())
            requests.append((start, end))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("ETag", '"fixed-archive"')
            self.end_headers()
            self.wfile.write(data[start : end + 1])

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/images.zip", data, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_partial_zip_matches_native_extraction_and_resumes_verified_files(range_server, tmp_path):
    url, data, requests = range_server
    remote = RangeArchive(url)
    with zipfile.ZipFile(remote) as index:
        infos = index.infolist()
    with zipfile.ZipFile(io.BytesIO(data)) as reference:
        for info in infos:
            target = tmp_path / info.filename
            result = fetch_member(remote, info, target)
            assert target.read_bytes() == reference.read(info)
            before = len(requests)
            assert fetch_member(remote, info, target) == result
            assert len(requests) == before
    assert remote.identity["size"] == len(data)


def test_zip_crc_corruption_cannot_create_a_completed_file(range_server, tmp_path):
    url, _, _ = range_server
    remote = RangeArchive(url)
    with zipfile.ZipFile(remote) as index:
        info = index.getinfo("stored.bin")
    target = tmp_path / "stored.bin"
    original_fetch = remote.fetch

    def corrupt(start, length):
        result = bytearray(original_fetch(start, length))
        result[30 + len(info.filename)] ^= 1
        return result

    remote.fetch = corrupt
    with pytest.raises(ValueError, match="CRC mismatch"):
        fetch_member(remote, info, target)
    assert not target.exists()


def test_zip_traversal_member_is_rejected(tmp_path):
    info = zipfile.ZipInfo("../escape.jpg")
    with pytest.raises(ValueError, match="Unsafe ZIP"):
        fetch_member(None, info, tmp_path / "image.jpg")
