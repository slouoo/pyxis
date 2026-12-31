"""Remote D3 immutable artifacts and scoped control."""
import json,os,hashlib
from pathlib import Path
from datetime import datetime,timezone
from pyxis.config import MORL_ROOT as ROOT
CONTROL = ROOT / "outputs" / "control"
def utc():return datetime.now(timezone.utc).isoformat()
def stamp():return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
def read(p):return json.loads(Path(p).read_text(),parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(4*1024**2),b""):h.update(b)
 return h.hexdigest()
def binding(p):return {"path":str(Path(p).resolve()),"sha256":sha(p)}
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def need(v,m):
 if not v:raise ValueError(m)
def verify(b):need(sha(b["path"])==b["sha256"],"Changed bound file "+b["path"]);return Path(b["path"])
def write_new(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open("x") as f:json.dump(v,f,indent=2,sort_keys=True,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
def append(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open("a") as f:f.write(json.dumps(v,sort_keys=True,allow_nan=False)+"\n");f.flush()
def update(p,v,backups):
 p=Path(p)
 if p.exists():write_new(Path(backups)/(p.name+".before_"+stamp()),read(p))
 t=p.with_name(p.name+".D3_"+str(os.getpid()));write_new(t,v);os.replace(t,p)
def identity(pid):
 try:
  x=(Path("/proc")/str(pid)/"stat").read_text().split(") ")[1].split()
  return {"pid":pid,"start_ticks":x[19],"state":x[0]}
 except FileNotFoundError:return None
