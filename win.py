"""Run GNU Make in an ASCII directory and execute recipes in the original project."""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent
env = dict(os.environ, LR1_ROOT=str(root), PYTHONUTF8="1")
env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
make = shutil.which("make.exe", path=env["PATH"])
if not make:
    sys.exit(f'GNU Make missing. Run "{sys.executable}" -m pip install gnumake==4.4.1')
with tempfile.TemporaryDirectory() as tmp:
    cwd = Path(tmp)
    (cwd / "run.py").write_text("""
import os, subprocess, sys
root = ROOT_LITERAL
args = [s.replace('@WORKSPACE@', root) for s in sys.argv[1:]]
if args[0] == 'python':
    args[0] = PY_LITERAL
sys.exit(subprocess.call(args, cwd=root))
""".replace("ROOT_LITERAL", ascii(str(root))).replace("PY_LITERAL", ascii(sys.executable)), encoding="ascii")
    makefile = (root / "Makefile").read_text(encoding="utf8")
    makefile = makefile.replace("$(CURDIR)", "@WORKSPACE@").replace("\n\t", "\n\tpython run.py ")
    (cwd / "Makefile").write_text(makefile, encoding="utf8")
    sys.exit(subprocess.call([make, *sys.argv[1:]], cwd=cwd, env=env))
