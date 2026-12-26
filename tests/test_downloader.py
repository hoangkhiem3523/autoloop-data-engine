"""Unit tests for parallel HTTP Range downloader, ABDM CLI builder, and archive extractor."""

from __future__ import annotations

import hashlib
import re
import threading
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from autoloop.data.download_kitti import (
    KITTI_TRACKING_URLS,
    build_abdm_add_cmd,
    download_file_parallel,
    extract_kitti_archives,
)


def _start_range_server(payload: bytes) -> tuple[ThreadingHTTPServer, str]:
    total = len(payload)

    class RangeHandler(BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.OK)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(total))
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            rng = self.headers.get("Range")
            if rng:
                match = re.match(r"bytes=(\d+)-(\d*)", rng)
                if match:
                    start = int(match.group(1))
                    end = int(match.group(2)) if match.group(2) else (total - 1)
                    end = min(end, total - 1)
                    chunk = payload[start : end + 1]
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return

            self.send_response(HTTPStatus.OK)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(total))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/test.bin"


def test_download_file_parallel_integrity_and_cleanup(tmp_path: Path) -> None:
    payload = bytes((i * 37 + 13) % 256 for i in range(256 * 1024))
    expected_sha = hashlib.sha256(payload).hexdigest()

    server, url = _start_range_server(payload)
    try:
        dest = tmp_path / "out" / "test.bin"
        download_file_parallel(
            url, dest, connections=4, chunk_size=16 * 1024, min_parallel_bytes=1024
        )
    finally:
        server.shutdown()
        server.server_close()

    assert dest.is_file()
    actual = dest.read_bytes()
    assert len(actual) == len(payload)
    assert hashlib.sha256(actual).hexdigest() == expected_sha
    leftover_parts = list(dest.parent.glob("*.part.*"))
    assert leftover_parts == []


def test_build_abdm_add_cmd_format(tmp_path: Path) -> None:
    cli = Path(r"D:\Apps\Tools\ABDownloadManager\ABDownloadManagerCli.exe")
    url = KITTI_TRACKING_URLS["image_2"]
    folder = tmp_path / "_archives"
    cmd = build_abdm_add_cmd(cli, url=url, folder=folder, filename="data_tracking_image_2.zip")
    assert cmd[:4] == [str(cli), "download", "add", "http"]
    assert f"--link={url}" in cmd
    assert f"--folder={folder.resolve()}" in cmd
    assert "--name=data_tracking_image_2.zip" in cmd
    assert "--start" in cmd

    cmd_paused = build_abdm_add_cmd(
        cli, url=url, folder=folder, filename="data_tracking_image_2.zip", start=False
    )
    assert "--start" not in cmd_paused


def test_extract_kitti_archives_and_missing_status(tmp_path: Path) -> None:
    archive_dir = tmp_path / "_archives"
    archive_dir.mkdir(parents=True)
    calib_zip = archive_dir / Path(KITTI_TRACKING_URLS["calib"]).name
    with zipfile.ZipFile(calib_zip, "w") as zf:
        zf.writestr("training/calib/0000.txt", "P2: 1 0 0 0\n")

    results = extract_kitti_archives(tmp_path, ["calib", "velodyne"])
    status_map = {r["component"]: r["status"] for r in results}
    assert status_map == {"calib": "extracted", "velodyne": "missing_archive"}
    assert (tmp_path / "training" / "calib" / "0000.txt").is_file()
