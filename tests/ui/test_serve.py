"""Test the UI server's routes, headers and refusals, against temporary folders."""

import base64
from collections.abc import Iterator
from dataclasses import replace
import gzip
import hashlib
import http.client
from pathlib import Path
import re
from urllib.parse import urlsplit

import pytest

from abyss.ui.serve import CONTENT_SECURITY_POLICY
from abyss.ui.serve import ServeConfig
from abyss.ui.serve import content_security_policy
from abyss.ui.serve import running_server
from abyss.ui.serve import split_vendor_path
from abyss.ui.vendor import Manifest
from abyss.ui.vendor import extract_package

IMPORT_MAP = b'\n{"imports": {"three": "/vendor/three/build/three.module.js"}}\n'
MAPPED_PAGE = b'<!doctype html><script type="importmap">' + IMPORT_MAP + b"</script>"


@pytest.fixture
def config(tmp_path: Path, fake_package) -> ServeConfig:
    """Lay out a UI, a vendor cache holding the test package, a clip and a model."""
    ui = tmp_path / "ui"
    (ui / "phone_web").mkdir(parents=True)
    (ui / "phone_web" / "index.html").write_text("<!doctype html><p>hi")
    (tmp_path / "secret.txt").write_text("outside")
    cache = tmp_path / "cache"
    pkg = fake_package.pkg
    extract_package(pkg, fake_package.tarball, cache / "npm" / pkg.folder_name)
    clips = tmp_path / "clips"
    clips.mkdir()
    (clips / "c.mjpeg").write_bytes(b"\xff\xd8\xff")
    model = tmp_path / "face_landmarker.task"
    model.write_bytes(b"model")
    (ui / "mapped").mkdir()
    (ui / "mapped" / "index.html").write_bytes(MAPPED_PAGE)
    splats = tmp_path / "splats"
    splats.mkdir()
    (splats / "s.json").write_text('{"file": "s.ply"}')
    models = tmp_path / "models"
    (models / "room").mkdir(parents=True)
    (models / "m.json").write_text('{"file": "room/m.gltf"}')
    (models / "room" / "m.gltf").write_text('{"asset": {"version": "2.0"}}')
    (models / "m.glb").write_bytes(b"glTF")
    (models / "face_landmarker.task").write_bytes(b"not the model")
    return ServeConfig(
        ui,
        cache,
        clips,
        Manifest((pkg,), ()),
        model_path=model,
        splats_dir=splats,
        models_dir=models,
    )


@pytest.fixture
def base(config: ServeConfig) -> Iterator[str]:
    """Serve the temporary folders on a free port."""
    with running_server(config) as url:
        yield url


def get(base: str, path: str) -> http.client.HTTPResponse:
    """Send a raw GET, so paths like ``..`` reach the server unnormalised."""
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname or "", parts.port)
    conn.request("GET", path)
    response = conn.getresponse()
    response.read()
    return response


def test_root_redirects_to_the_phone_ui(base: str) -> None:
    """The bare host lands on the phone UI."""
    response = get(base, "/")
    assert response.status == 302
    assert response.getheader("Location") == "/phone_web/"


def test_ui_folder_serves_index_with_csp(base: str) -> None:
    """A UI folder serves its index, with the policy, revalidated every load."""
    response = get(base, "/phone_web/")
    assert response.status == 200
    assert response.getheader("Content-Type", "").startswith("text/html")
    assert response.getheader("Content-Security-Policy") == CONTENT_SECURITY_POLICY
    assert response.getheader("Cache-Control") == "no-cache"
    assert response.getheader("ETag")


def test_csp_blocks_other_hosts() -> None:
    """The point of the policy: fetches go to this server or the page's own blobs."""
    directives = [d.split(" ", 1) for d in CONTENT_SECURITY_POLICY.split("; ")]
    assert ["connect-src", "'self' blob:"] in directives
    assert "wasm-unsafe-eval" in CONTENT_SECURITY_POLICY


def test_errors_carry_the_csp_too(base: str) -> None:
    """An error page is a page too, and gets the same policy."""
    response = get(base, "/phone_web/nope.js")
    assert response.status == 404
    assert response.getheader("Content-Security-Policy") == CONTENT_SECURITY_POLICY


def test_traversal_is_refused(base: str) -> None:
    """A path that climbs out of a served folder is refused."""
    assert get(base, "/../secret.txt").status == 403
    assert get(base, "/clips/../secret.txt").status == 403


def test_scoped_vendor_file_is_served_with_its_type(base: str) -> None:
    """A scoped package's file is found, and wasm goes out as wasm."""
    response = get(base, "/vendor/@scope/thing/lib/b.wasm")
    assert response.status == 200
    assert response.getheader("Content-Type") == "application/wasm"


def test_unlisted_or_unknown_vendor_paths_are_404(base: str) -> None:
    """Only manifest files are served from the vendor cache."""
    assert get(base, "/vendor/@scope/thing/README.md").status == 404
    assert get(base, "/vendor/other/x.js").status == 404
    assert get(base, "/vendor/@scope/thing").status == 404


def test_tampered_vendor_file_is_refused(
    config: ServeConfig, base: str, fake_package
) -> None:
    """A cache edited after extraction answers 500, never the edited bytes."""
    (
        config.vendor_cache / "npm" / fake_package.pkg.folder_name / "lib" / "a.js"
    ).write_text("alert(1)")
    assert get(base, "/vendor/@scope/thing/lib/a.js").status == 500


def test_model_and_clips(base: str) -> None:
    """The model and the clips have their own routes."""
    assert get(base, "/models/face_landmarker.task").status == 200
    response = get(base, "/clips/c.mjpeg")
    assert response.status == 200
    assert response.getheader("Content-Type") == "video/x-motion-jpeg"


def test_split_vendor_path() -> None:
    """Scoped names take two segments, plain names one."""
    assert split_vendor_path("three/build/three.module.js") == (
        "three",
        "build/three.module.js",
    )
    assert split_vendor_path("@a/b/c/d.js") == ("@a/b", "c/d.js")
    assert split_vendor_path("@a/b") is None


def test_config_route_serves_json_and_names_unknown_devices(base: str) -> None:
    """Known devices give the document, an unknown one a 404, never a default."""
    response = get(base, "/config.json?camera=g7_webcam")
    assert response.status == 200
    assert response.getheader("Content-Type") == "application/json"
    assert get(base, "/config.json?camera=nope").status == 404


def test_scene_route_needs_a_known_screen(base: str) -> None:
    """The scene is per panel: no screen is a 400, an unknown one a 404."""
    response = get(base, "/scene.json?screen=g7_internal")
    assert response.status == 200
    assert response.getheader("Content-Type") == "application/json"
    assert get(base, "/scene.json").status == 400
    assert get(base, "/scene.json?screen=nope").status == 404


def read_version(base: str) -> str:
    """Fetch /version.js and pull the string out of its one export."""
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname or "", parts.port)
    conn.request("GET", "/version.js")
    response = conn.getresponse()
    assert response.status == 200
    assert response.getheader("Content-Type") == "text/javascript; charset=utf-8"
    assert response.getheader("Cache-Control") == "no-store"
    body = response.read().decode()
    match = re.fullmatch(r'export const VERSION = "ui ([0-9a-f]{8})";\n', body)
    assert match, body
    return match.group(1)


def test_version_follows_the_ui_files(base: str, config: ServeConfig) -> None:
    """Any edit under ui/ changes the version the page shows, with no restart."""
    before = read_version(base)
    assert read_version(base) == before
    (config.ui_root / "phone_web" / "index.html").write_text("<!doctype html><p>bye")
    assert read_version(base) != before


def fetch(
    base: str, path: str, headers: dict[str, str] | None = None
) -> tuple[http.client.HTTPResponse, bytes]:
    """Send a GET with headers and return the response with its body."""
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname or "", parts.port)
    conn.request("GET", path, headers=headers or {})
    response = conn.getresponse()
    return response, response.read()


@pytest.fixture
def big_script(config: ServeConfig) -> bytes:
    """Write a script large enough to be compressed."""
    data = ("export const x = 1;\n" * 500).encode()
    (config.ui_root / "phone_web" / "big.js").write_bytes(data)
    return data


def test_files_revalidate_with_an_etag(base: str, big_script: bytes) -> None:
    """A file carries an ETag and no-cache; asked again with it, the answer is 304."""
    response, body = fetch(base, "/phone_web/big.js")
    assert body == big_script
    assert response.getheader("Cache-Control") == "no-cache"
    etag = response.getheader("ETag")
    assert etag
    again, empty = fetch(base, "/phone_web/big.js", {"If-None-Match": etag})
    assert again.status == 304
    assert empty == b""
    assert again.getheader("ETag") == etag


def test_a_changed_file_is_sent_again(
    base: str, config: ServeConfig, big_script: bytes
) -> None:
    """The ETag is the content: an edit makes the old one stale."""
    etag = fetch(base, "/phone_web/big.js")[0].getheader("ETag") or ""
    (config.ui_root / "phone_web" / "big.js").write_bytes(big_script + b"// edit\n")
    response, body = fetch(base, "/phone_web/big.js", {"If-None-Match": etag})
    assert response.status == 200
    assert body.endswith(b"// edit\n")


def test_text_is_gzipped_when_accepted(base: str, big_script: bytes) -> None:
    """Gzip on request, with its own ETag; plain bytes otherwise."""
    zipped, body = fetch(base, "/phone_web/big.js", {"Accept-Encoding": "gzip, br"})
    assert zipped.getheader("Content-Encoding") == "gzip"
    assert zipped.getheader("Vary") == "Accept-Encoding"
    assert gzip.decompress(body) == big_script
    assert len(body) < len(big_script) / 10
    plain, raw = fetch(base, "/phone_web/big.js")
    assert plain.getheader("Content-Encoding") is None
    assert raw == big_script
    assert zipped.getheader("ETag") != plain.getheader("ETag")
    refused, _ = fetch(base, "/phone_web/big.js", {"Accept-Encoding": "gzip;q=0"})
    assert refused.getheader("Content-Encoding") is None


def test_generated_routes_are_never_cached(base: str) -> None:
    """Config, scene and version are built per request, so no-store, no ETag."""
    for path in ("/config.json", "/scene.json?screen=g7_internal", "/version.js"):
        response, _ = fetch(base, path)
        assert response.getheader("Cache-Control") == "no-store", path
        assert response.getheader("ETag") is None, path


def test_import_map_is_allowed_by_its_hash_and_nothing_else(base: str) -> None:
    """A page's import map is allowed by its hash; other pages keep the base policy."""
    digest = base64.b64encode(hashlib.sha256(IMPORT_MAP).digest()).decode()
    response = get(base, "/mapped/")
    policy = response.getheader("Content-Security-Policy", "")
    script_src = next(d for d in policy.split("; ") if d.startswith("script-src "))
    assert f"'sha256-{digest}'" in script_src
    assert "unsafe-inline" not in policy
    assert policy == content_security_policy(MAPPED_PAGE)
    assert get(base, "/phone_web/").getheader("Content-Security-Policy") == (
        CONTENT_SECURITY_POLICY
    )


def test_import_map_hash_survives_a_304(base: str) -> None:
    """A revalidated page keeps its hash: a browser stores the 304's headers."""
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname or "", parts.port)
    conn.request("GET", "/mapped/")
    first = conn.getresponse()
    first.read()
    conn.request(
        "GET", "/mapped/", headers={"If-None-Match": first.getheader("ETag", "")}
    )
    second = conn.getresponse()
    second.read()
    assert second.status == 304
    assert second.getheader("Content-Security-Policy") == content_security_policy(
        MAPPED_PAGE
    )
    conn.request("GET", "/phone_web/nope.js")
    third = conn.getresponse()
    third.read()
    assert third.getheader("Content-Security-Policy") == CONTENT_SECURITY_POLICY


def test_splats_route_serves_inside_its_folder(base: str) -> None:
    """Splat files come from the splats folder, and may not climb out of it."""
    response = get(base, "/splats/s.json")
    assert response.status == 200
    assert response.getheader("Content-Type") == "application/json"
    assert get(base, "/splats/../secret.txt").status == 403
    assert get(base, "/splats/missing.ply").status == 404


def test_splats_route_without_a_folder_is_404(config: ServeConfig) -> None:
    """A server with no splats folder answers 404 rather than guessing one."""
    with running_server(replace(config, splats_dir=None)) as url:
        assert get(url, "/splats/s.json").status == 404


def test_models_route_serves_inside_its_folder(base: str) -> None:
    """Model files come from the models folder, subfolders included, not above it."""
    response = get(base, "/models/m.json")
    assert response.status == 200
    assert response.getheader("Content-Type") == "application/json"
    gltf = get(base, "/models/room/m.gltf")
    assert gltf.status == 200
    assert gltf.getheader("Content-Type") == "model/gltf+json"
    assert get(base, "/models/m.glb").getheader("Content-Type") == "model/gltf-binary"
    assert get(base, "/models/../secret.txt").status == 403
    assert get(base, "/models/missing.glb").status == 404


def test_face_model_is_not_shadowed_by_the_models_folder(base: str) -> None:
    """The landmarker's path is matched first: a file of that name is never served."""
    conn_base = urlsplit(base)
    conn = http.client.HTTPConnection(conn_base.hostname or "", conn_base.port)
    conn.request("GET", "/models/face_landmarker.task")
    assert conn.getresponse().read() == b"model"


def test_models_route_without_a_folder_is_404(config: ServeConfig) -> None:
    """A server with no models folder answers 404 rather than guessing one."""
    with running_server(replace(config, models_dir=None)) as url:
        assert get(url, "/models/m.json").status == 404
