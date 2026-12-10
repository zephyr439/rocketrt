"""Download the demo's sample videos (about 430 MB) from the GitHub release and unpack them into data/.

The web demo lists them in three groups: the original training set, public footage collected later (partly used
for training) and public footage never used for training. Licences / sources: data/test_web*/MANIFEST.md.
usage: python tools/get_samples.py [--keep]   (--keep: keep data/samples.zip after unpacking; uses the GitHub CLI `gh` if installed and logged in; for a private
                                           repository either that or a token in the GITHUB_TOKEN variable)
"""
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO, TAG, ASSET = "zephyr439/rocketrt", "v3.2", "samples.zip"


def download(dst):
    if shutil.which("gh"):
        r = subprocess.run(["gh", "release", "download", TAG, "-R", REPO, "-p", ASSET, "-O", str(dst), "--clobber"])
        if r.returncode == 0:
            return
        print("gh download failed, trying HTTPS ...")
    tok = os.environ.get("GITHUB_TOKEN")
    hdr = {"Accept": "application/vnd.github+json"}
    if tok:
        hdr["Authorization"] = f"Bearer {tok}"
    rel = json.load(urllib.request.urlopen(urllib.request.Request(
        f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}", headers=hdr)))
    asset = next(x for x in rel["assets"] if x["name"] == ASSET)
    req = urllib.request.Request(asset["url"], headers={**hdr, "Accept": "application/octet-stream"})
    with urllib.request.urlopen(req) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)


def main():
    zp = ROOT / "data" / ASSET
    zp.parent.mkdir(parents=True, exist_ok=True)
    if not zp.exists():
        print(f"downloading {ASSET} from {REPO} release {TAG} ...", flush=True)
        try:
            download(zp)
        except Exception as e:
            zp.unlink(missing_ok=True)
            sys.exit(f"download failed ({e}). Download {ASSET} by hand from the release page "
                     f"https://github.com/{REPO}/releases/tag/{TAG} and put it in data/, then run this again.")
    with zipfile.ZipFile(zp) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        for n in names:
            if not n.startswith("data/") or ".." in Path(n).parts:
                sys.exit(f"unexpected path in archive: {n}")
        z.extractall(ROOT)
    if "--keep" not in sys.argv:
        zp.unlink()                                  # the videos are unpacked; the archive is not needed any more
    print(f"unpacked {len(names)} files into data/. Start the demo: python -m rocketrt.app")


if __name__ == "__main__":
    main()
