"""Launch Flower on Windows with ASCII paths for Ray child processes."""
import os
import subprocess
import sys
import tempfile
import re
from pathlib import Path

if len(sys.argv)!=3 or sys.argv[1] not in ("virtual","mixed","failure") or not re.fullmatch("[a-z0-9_-]+",sys.argv[2]):
    raise SystemExit("python run5.py virtual|mixed|failure run_name")
mode,name = sys.argv[1:]
base = Path(__file__).resolve().parent
if (base/"results"/name).exists():
    raise SystemExit("Choose a new run name")
drive = next(c+":" for c in "RSTUVWXYZ" if not Path(c+":/").exists())
subprocess.run(["subst",drive,str(base.parent)],check=True)
try:
    root = Path(drive+"/")
    app = root/base.name/"code/host"
    scripts = root/".venv/Scripts"
    py = str(scripts/"python.exe")
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ,PYTHONPATH=str(app),PYTHONUTF8="1",OPENBLAS_NUM_THREADS="1",
                   FLWR_TELEMETRY_ENABLED="0",RAY_USAGE_STATS_ENABLED="0")
        env["PATH"] = os.pathsep.join([tmp,str(scripts),env["PATH"]])
        subprocess.run([py,"-c", """
from pip._vendor.distlib.scripts import ScriptMaker
import sys
maker = ScriptMaker(None,sys.argv[1])
maker.executable = sys.executable
maker.variants = {''}
maker.make("flwr=flwr.cli.app:app")
maker.make("flower-simulation=flwr.simulation.run_simulation:run_simulation_from_cli")
""",tmp],check=True,env=env,cwd=app)
        args = [str(Path(tmp)/"flwr.exe"),"run",".","--run-config",
                f'output="{name}" hardware={str(mode=="mixed").lower()}']
        log = base/"results"/(name+".log")
        if mode=="failure":
            args[-1] += " fail-client=1 fail-round=2"
        with log.open("wb") as f:
            result = subprocess.run(args,env=env,cwd=app,stdout=f,stderr=subprocess.STDOUT,timeout=240)
        print(log.read_text(encoding="utf8",errors="replace")[-650:])
        result.check_returncode()
        subprocess.run([sys.executable, str(base/"code/host/verify.py"),
                        str(base/"results"/name)], check=True)
finally:
    subprocess.run(["subst",drive,"/D"],check=True)

