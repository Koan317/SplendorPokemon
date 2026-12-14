"""Build the portable static game from its browser entry point, using Python's standard library."""
import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
NAME = "SplendorPokemon"
ZIP = ROOT / "dist" / (NAME + ".zip")


def source(name):
    file = (ROOT / name).resolve()
    if not file.is_relative_to(ROOT) or file.relative_to(ROOT).as_posix() != name:
        raise ValueError(f"Invalid asset path: {name}")
    return file


def text(name):
    return source(name).read_text(encoding="utf-8-sig")


def release_files():
    html = text("index.html")
    css = text("styles.css")
    scripts = list(re.finditer(r'<script src="([^"]+)"></script>', html))
    names = [s[1] for s in scripts]
    if not names or names[-1] != "src/ui/startup.js" or len(set(names)) != len(names):
        raise ValueError("Check browser script order and duplicates")
    # Keep the source page's order. Refuse to silently discard markup between scripts.
    block = html[scripts[0].start():scripts[-1].end()]
    for script in scripts:
        block = block.replace(script[0], "", 1)
    if block.strip():
        raise ValueError("Unexpected content in browser script block")
    entry = html[:scripts[0].start()] + '<script src="game.js"></script>' + html[scripts[-1].end():]
    models = re.findall(r'"(models/[^"]+\.json)"', text("src/ai/policy.js"))
    if len(set(models)) != 6:
        raise ValueError("Expected the six accepted AI models")
    assets = {f: json.loads(text(f)) for f in ["assets/data/cards.json", "assets/data/trainers.json", *models]}
    data = json.dumps(assets, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    code = "globalThis.SPLENDOR_ASSETS=" + data + ";\n"
    code += "\n;\n".join(f"// {name}\n{text(name)}" for name in names)
    yield "index.html", entry.encode()
    yield "styles.css", css.encode()
    yield "game.js", code.encode()
    yield "README.txt", text("docs/PLAY.txt").encode("utf-8-sig")

    cards = {card["src"] for deck in assets["assets/data/cards.json"].values() for card in deck}
    tokens = set(re.findall(r'"(assets/tokens/[^"]+\.png)"', text("src/core/constants.js")))
    backs = set(re.findall(r"""url\(['"]?([^'")]+)['"]?\)""", css))
    if (len(cards), len(tokens), len(backs)) != (90, 6, 5):
        raise ValueError("Check card faces, token art and card backs")
    for name in sorted(cards | tokens | backs):
        image = source(name).read_bytes()
        if not image.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Invalid image: {name}")
        yield name, image


def build():
    ZIP.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ZIP.parent) as temp:
        target = Path(temp) / ZIP.name
        with ZipFile(target, "w") as archive:
            for name, data in release_files():
                info = ZipInfo(f"{NAME}/{name}")
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                method = ZIP_STORED if name.endswith(".png") else ZIP_DEFLATED
                archive.writestr(info, data, compress_type=method)
        with ZipFile(target) as archive:
            if archive.testzip() is not None:
                raise ValueError("Bad ZIP checksum")
        target.replace(ZIP)
    digest = hashlib.sha256(ZIP.read_bytes()).hexdigest()
    ZIP.with_suffix(".zip.sha256").write_text(f"{digest}  {ZIP.name}\n", encoding="ascii")
    print(ZIP, ZIP.stat().st_size, digest)


def check():
    digest = hashlib.sha256(ZIP.read_bytes()).hexdigest()
    if ZIP.with_suffix(".zip.sha256").read_text(encoding="ascii").split()[0] != digest:
        raise ValueError("ZIP digest mismatch")
    with tempfile.TemporaryDirectory(prefix="splendor-test-") as temp, ZipFile(ZIP) as archive:
        # Extract only the expected files and compare the actual bytes to the source build.
        expected = []
        for name, data in release_files():
            member = f"{NAME}/{name}"
            expected.append(member)
            if archive.read(member) != data:
                raise ValueError(f"Stale or changed asset: {name}")
            archive.extract(member, temp)
        if archive.namelist() != expected:
            raise ValueError("Unexpected archive members")
        print(f"Verified {len(expected)} files, SHA-256 {digest}", flush=True)
        subprocess.run(["node", "tests/browser.cjs", "--release", str(Path(temp) / NAME)],
                       cwd=ROOT, check=True)


def serve():
    # Keep the original localhost save origin. Serve only the player files.
    with tempfile.TemporaryDirectory(prefix="splendor-play-") as temp:
        for name, data in release_files():
            target = Path(temp) / name
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(data)
        handler = partial(SimpleHTTPRequestHandler, directory=temp)
        with ThreadingHTTPServer(("127.0.0.1", 8000), handler) as server:
            url = "http://localhost:8000/index.html"
            print(url, " - Ctrl+C to stop", flush=True)
            webbrowser.open(url)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify ZIP and play the Chrome regression fixture")
    mode.add_argument("--serve", action="store_true", help="start local game on port 8000")
    args = parser.parse_args()
    if args.check:
        check()
    elif args.serve:
        serve()
    else:
        build()
