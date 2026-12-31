"""Package executable offline lab and optional language interface."""

from pathlib import Path
import json, sys, zipfile

root = Path(__file__).resolve().parent


def html():
    page = (root / "index.html").read_text(encoding="utf-8")
    for key, name in [
        ("SIMULATOR", "worlds"),
        ("NETWORKS", "learning"),
        ("RESEARCH", "research"),
        ("INTERFACE", "interface"),
    ]:
        source = (root / (name + ".js")).read_text(encoding="utf-8")
        assert "</script" not in source.lower()
        page = page.replace("/*" + key + "*/", source)
    return page.replace(
        "/*WEIGHTS*/",
        json.dumps(
            json.loads((root / "policy.json").read_text(encoding="utf-8"))["weights"]
        ),
    )


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.write_text(html(), encoding="utf-8")
    if len(sys.argv) > 2:
        with zipfile.ZipFile(sys.argv[2], "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("SenseLab15/SenseLab15.html", dest.read_bytes())
            for filename in ["start.py", "server.py", "START.txt"]:
                z.write(root / filename, "SenseLab15/" + filename)
            for filename in [
                "language.py",
                "adapter.py",
                "memory.py",
                "beliefs.py",
                "decoder.safetensors",
                "models.sha256",
                "requirements.txt",
                "fetch.py",
            ]:
                z.write(root.parent / "v13" / filename, "SenseLab15/v13/" + filename)
            for file in sorted(root.iterdir()):
                if (
                    file.suffix in {".md", ".js", ".py", ".json", ".txt"}
                    or file.name == "index.html"
                ):
                    z.write(file, "SenseLab15/v15/" + file.name)
