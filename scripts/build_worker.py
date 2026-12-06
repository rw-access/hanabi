"""Stage the public board and the Python modules used by online games."""
from base64 import b85encode
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile, rmtree
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hanabi.server import TEAMMATES

MODULES = (
    "__init__.py", "rooms.py", "game.py", "beliefs.py", "bots.py", "group_policy.py", "hosted_partner.py", "accelerated.py",
    "team_curriculum.py", "team_distill.py", "arena.py", "conventions.py", "evaluate.py", "train.py",
    "learner.py", "literal_specialist.py", "distill_ranker.py", "action_student.py", "clue_ranker.py",
    "discard_policy.py", "partner_model.py", "pragmatic_belief.py",
)
ASSETS = (
    "index.html", "app.js", "room-client.js", "styles.css", "cards.css", "deck.webp", "icon.png",
    "solo-worker.js", "solo-policy.js", "recurrent.weights",
)
CURRICULUM = ROOT / "docs/training-20261205-evening/mixed/curriculum.npz"
CURRICULUM_SHA256 = "2ed2bbc36c1b091f0853b80295c255ef58595eacecacc499bebc8030feb8be01"
BALANCE = ROOT / "docs/training-20261206-2p-transfer"


def build():
    if not (ROOT / "python_modules" / "workers" / "__init__.py").is_file():
        raise SystemExit("Install the Python Workers SDK following worker/README.md before building.")
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    # Stage a complete release first so stale files cannot enter the public bundle.
    with TemporaryDirectory(dir=dist) as temp:
        stage = Path(temp)
        package = stage / "worker" / "hanabi"
        package.mkdir(parents=True)
        copyfile(ROOT / "worker" / "entry.py", package.parent / "entry.py")
        for name in MODULES:
            copyfile(ROOT / "hanabi" / name, package / name)
        checkpoint = CURRICULUM.read_bytes()
        if sha256(checkpoint).hexdigest() != CURRICULUM_SHA256:
            raise ValueError("The hosted model differs from the published checkpoint")
        recurrent = (BALANCE / "models" / "balance.npz").read_bytes()
        receipt = json.loads((BALANCE / "browser" / "browser-final-balance.json").read_text())
        revision = sha256((ROOT / "hanabi" / "static" / "recurrent.weights").read_bytes()).hexdigest()
        if sha256(recurrent).hexdigest() != receipt["checkpoint_sha256"] or revision != receipt["browser_weights_sha256"]:
            raise ValueError("The Balance assets differ from the verified browser export")
        # Hosted inference reads the verified browser asset from the Assets binding.
        (package / "hosted_weights.py").write_text(
            f"CHECKPOINT = {b85encode(checkpoint)!r}\nRECURRENT_REVISION = {revision!r}\n"
        )

        board = stage / "assets" / "play" / "hanabi"
        board.mkdir(parents=True)
        for name in ASSETS:
            copyfile(ROOT / "hanabi" / "static" / name, board / name)
        index = board / "index.html"
        html = index.read_text()
        teammate, rules = TEAMMATES["adaptive"]
        replacements = {
            '<html lang="en">': '<html lang="en" data-rooms="enabled">',
            "{{teammate}}": teammate,
            "{{teammate_rules}}": rules,
            "{{recording_hidden}}": "hidden",
        }
        for template, value in replacements.items():
            if template not in html:
                raise ValueError(f"Missing board template marker {template}")
            html = html.replace(template, value)
        index.write_text(html)
        shell = sha256()
        for name in ASSETS:
            shell.update((board / name).read_bytes())
        offline = (ROOT / "hanabi" / "static" / "solo-offline.js").read_text()
        (board / "solo-offline.js").write_text(offline.replace("{{offline_version}}", shell.hexdigest()[:16]))

        for name in ("worker", "assets"):
            dest = dist / name
            if dest.exists():
                rmtree(dest)
            (stage / name).rename(dest)


if __name__ == "__main__":
    build()
