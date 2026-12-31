"""Registered resource-only timing and throughput policy; no molecular decisions."""
import json,time,os
from pathlib import Path
from .common import read,need
def limited(cfg, now=None, boottime=None):
 r=cfg["resources"]["timed_cpu_policy"];p=Path(r["clock_record"])
 if not p.exists():return False
 x=read(p);now=time.time() if now is None else now
 if boottime is None:boottime=time.clock_gettime(time.CLOCK_BOOTTIME)
 return now>=x["deadline_unix"] or boottime>=x["deadline_boottime"]
def effective_cpus(cfg,now=None,boottime=None):
 r=cfg["resources"]["timed_cpu_policy"]
 return list(r["limited_cpus"] if limited(cfg,now,boottime) else r["initial_cpus"])
def protocol_cpus(cfg,created,boottime=None):
 r=cfg["resources"]["timed_cpu_policy"];p=Path(r["clock_record"])
 if not p.exists():return r["initial_cpus"]
 x=read(p)
 return r["limited_cpus"] if created>=x["deadline_unix"] or (boottime is not None and boottime>=x["deadline_boottime"]) else r["initial_cpus"]
def check_policy(cfg):
 r=cfg["resources"]["timed_cpu_policy"]
 a,b=r["initial_cpus"],r["limited_cpus"]
 need(a==list(range(512)) and b==sorted(set(b)) and set(b)<=set(a),"Invalid scoped CPU schedule")
 need(len(b)/512<=.6 and r["duration_seconds"]==64800,"Human deadline/fraction drift")
 from .worker import resource_pairs
 need(len(resource_pairs(a))==256 and len(resource_pairs(b))==152,"Incomplete SMT registration")
 return True
class RateTuner:
 """One bounded initial/candidate throughput test; lower limit drains active work."""
 def __init__(self,initial,maximum,window,gain):
  self.limit=int(initial);self.maximum=int(maximum);self.window=window;self.gain=gain
  self.mode="baseline";self.anchor=None;self.baseline=None;self.records=[]
 def update(self,now,counter,busy):
  if self.mode=="selected" or self.maximum<=self.limit and self.mode=="baseline":return None
  if busy<self.limit:
   self.anchor=None;return None
  if self.anchor is None:
   self.anchor=(now,counter);return None
  elapsed=now-self.anchor[0]
  if elapsed<self.window:return None
  rate=(counter-self.anchor[1])/elapsed
  self.anchor=None
  if rate<=0:return None
  entry=dict(mode=self.mode,limit=self.limit,elapsed_seconds=elapsed,throughput=rate)
  if self.mode=="baseline":
   self.baseline=rate;self.initial=self.limit;self.limit=self.maximum;self.mode="candidate"
   entry["decision"]="try_registered_higher_concurrency"
  else:
   entry["baseline_throughput"]=self.baseline
   entry["gain"]=rate/self.baseline-1
   if rate<self.baseline*(1+self.gain):self.limit=self.initial
   self.mode="selected";entry["decision"]="retain_candidate" if self.limit==self.maximum else "drain_to_initial"
  entry["selected_limit"]=self.limit;self.records.append(entry);return entry
