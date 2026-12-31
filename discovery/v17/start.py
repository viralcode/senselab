"""Local installer and launcher. Use Python 3.11 or 3.12 on a desktop with internet."""

from pathlib import Path
import venv, sys, os, subprocess, hashlib

root = Path(__file__).resolve().parent
base = root if (root / "v13").is_dir() else root.parent
source = base / "v13"
directory = base / "work"
if sys.version_info[:2] not in [(3, 11), (3, 12)]:
    sys.exit("Select Python 3.11 or 3.12 for this build.")
directory.mkdir(exist_ok=True)
env = directory / "v13-env"
python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
if not python.exists():
    print("Creating a local Python environment in", env, flush=True)
    venv.EnvBuilder(with_pip=True).create(env)


def run(*args):
    subprocess.run([str(python), *map(str, args)], check=True, cwd=root)


digest = hashlib.sha256((source / "requirements.txt").read_bytes()).hexdigest()
done = env / "installed.txt"
if not done.exists() or done.read_text() != digest:
    print(
        "Installing PyTorch and language model dependencies for the first launch",
        flush=True,
    )
    if sys.platform != "darwin":
        run(
            "-m",
            "pip",
            "install",
            "torch==2.6.0",
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
        )
    run("-m", "pip", "install", "-r", source / "requirements.txt")
    done.write_text(digest)
run(source / "fetch.py")
run("server.py", "--open", *sys.argv[1:])
