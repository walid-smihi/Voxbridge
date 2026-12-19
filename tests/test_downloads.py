import functools
import hashlib
import http.server
import tarfile
import threading
import zipfile

import pytest

from voxbridge import downloads


@pytest.fixture
def server(tmp_path):
    root = tmp_path / "www"
    (root / "pack").mkdir(parents=True)
    (root / "pack" / "data.txt").write_text("ok")
    with zipfile.ZipFile(root / "pack.zip", "w") as file:
        file.write(root / "pack" / "data.txt", "pack/data.txt")
    with tarfile.open(root / "pack.tar.bz2", "w:bz2") as file:
        file.add(root / "pack", "pack")

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *_args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=root))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield root, f"http://127.0.0.1:{httpd.server_port}/"
    httpd.shutdown()


def package(url, target, sha256=""):
    return downloads.Package("Test", url, 1, lambda: target, (target / "data.txt").is_file, sha256)


@pytest.mark.parametrize("name", ["pack.zip", "pack.tar.bz2"])
def test_install_replaces_the_old_version(server, home, name):
    root, url = server
    target = home / "installed"
    target.mkdir()
    (target / "old.txt").touch()
    digest = hashlib.sha256((root / name).read_bytes()).hexdigest()

    seen = []
    downloads.install(package(url + name, target, digest), lambda *args: seen.append(args))

    assert [path.name for path in target.iterdir()] == ["data.txt"]
    assert seen[-1] == (0, 0)
    assert not list(home.glob("download-*"))


def test_failures_leave_the_existing_install_alone(server, home):
    _, url = server
    target = home / "installed"
    target.mkdir()
    (target / "data.txt").write_text("ancien")
    for broken in (package(url + "absent.zip", target), package(url + "pack.zip", target, "0" * 64)):
        with pytest.raises(downloads.DownloadError):
            downloads.install(broken, lambda *_: None)
    assert (target / "data.txt").read_text() == "ancien"


def test_tar_without_data_filter(server, home, monkeypatch):
    monkeypatch.delattr(downloads.tarfile, "data_filter", raising=False)
    _, url = server
    target = home / "installed"
    downloads.install(package(url + "pack.tar.bz2", target), lambda *_: None)
    assert (target / "data.txt").read_text() == "ok"


def test_system_certificates_are_used():
    context = downloads._ssl_context()
    assert type(context).__module__.startswith("truststore")


def test_errors_are_readable():
    import ssl
    import urllib.error

    certificate = urllib.error.URLError(ssl.SSLCertVerificationError("unable to get local issuer"))
    assert "antivirus" in downloads._explain(certificate)
    assert "Internet" in downloads._explain(urllib.error.URLError(TimeoutError()))


def test_single_file_model_is_checked_and_moved(server, home):
    root, url = server
    (root / "model.gguf").write_bytes(b"GGUF modele")
    target = home / "models" / "model.gguf"
    digest = hashlib.sha256(b"GGUF modele").hexdigest()
    package = downloads.Package(
        "Test", url + "model.gguf", 1, lambda: target, target.is_file, digest, archive=False
    )
    downloads.install(package, lambda *_: None)
    assert target.read_bytes() == b"GGUF modele"
    assert not list(target.parent.glob("download-*"))
