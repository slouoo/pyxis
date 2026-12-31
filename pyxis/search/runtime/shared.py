"""O3 transactional budget cache with immutable first-success generation trace.

The frozen budget_b1 implementation is copied below. Only successful trace
insertion is added to its score/metadata commit transaction; reservations,
calls, success caps, failed-owner accounting and cache-hit order are unchanged.
"""
import json,sqlite3,time,os,copy
from .selector import digest
from pathlib import Path
from rdkit import Chem
from .search_chemistry import UtilityScorer as CoreScorer
from .scoring import canonical_identity
from pyxis.model.morl.scoring import DockingBudgetExhausted

def connect(path):
    c=sqlite3.connect(str(path),timeout=60,isolation_level=None)
    c.execute("PRAGMA busy_timeout=60000")
    c.execute("PRAGMA synchronous=NORMAL")
    return c

def initialize(path,target=3000,cap=3600,epoch_limit=None):
    if not (0<target<=cap):raise ValueError("Require 0<target<=cap")
    c=connect(path)
    c.execute("PRAGMA journal_mode=WAL")
    limit=target if epoch_limit is None else epoch_limit
    if type(limit) is not int or not 0<limit<=target:raise ValueError("Invalid epoch limit")
    c.execute("CREATE TABLE epoch_gate(id INTEGER PRIMARY KEY,epoch INTEGER,success_limit INTEGER,stops INTEGER)")
    c.execute("INSERT INTO epoch_gate VALUES(1,0,?,0)",(limit,))
    c.execute("CREATE TABLE stats(id INTEGER PRIMARY KEY, requests INTEGER, cache_hits INTEGER, docking_calls INTEGER, docking_successes INTEGER, valid_smiles_requests INTEGER, invalid_smiles_requests INTEGER, budget_blocked_requests INTEGER, inflight INTEGER, target INTEGER, cap INTEGER)")
    c.execute("INSERT INTO stats VALUES(1,0,0,0,0,0,0,0,0,?,?)",(target,cap))
    c.execute("CREATE TABLE scores(key TEXT PRIMARY KEY, owner TEXT, valid INTEGER, record TEXT, success_index INTEGER UNIQUE)")
    c.execute("CREATE TABLE tree_states(owner TEXT PRIMARY KEY, state TEXT, detail TEXT)")
    c.execute("CREATE TABLE observations(owner TEXT,key TEXT,PRIMARY KEY(owner,key))")
    c.execute("CREATE TABLE successful_traces(key TEXT PRIMARY KEY, success_index INTEGER UNIQUE NOT NULL, owner TEXT NOT NULL, trace_json TEXT NOT NULL, trace_sha256 TEXT NOT NULL, record_sha256 TEXT NOT NULL, FOREIGN KEY(key) REFERENCES scores(key))")
    c.close()

def snapshot(path):
    c=connect(path);c.row_factory=sqlite3.Row
    d=dict(c.execute("SELECT * FROM stats").fetchone());c.close()
    return d

def export(path,output):
    c=connect(path)
    data=[json.loads(r[0]) for r in c.execute("SELECT record FROM scores WHERE record IS NOT NULL ORDER BY rowid")]
    c.close()
    with Path(output).open("x") as f:
        for r in data:f.write(json.dumps(r,allow_nan=False)+"\n")
    return data

class SharedScorer:
    def __init__(self,db,config,owner):
        self.db=str(db);self.owner=owner;self.local=CoreScorer(config,artifact_dir=Path(db).parent / "scoring_artifacts")
        self.conn=connect(db);self.tree_probe=None
    def trace_context(self):
        """TrackingScorer must provide the original complete generated tokens."""
        raise NotImplementedError("O3 first-success trace_context is required")
    def score(self,smiles):
        identity=canonical_identity(smiles)
        valid=identity['valid'];canonical=identity['canonical'];key=identity['score_key']
        c=self.conn
        column="valid_smiles_requests" if valid else "invalid_smiles_requests"
        c.execute("UPDATE stats SET requests=requests+1,"+column+"="+column+"+1")
        while True:
            c.execute("BEGIN IMMEDIATE")
            old=c.execute("SELECT record FROM scores WHERE key=?",(key,)).fetchone()
            calls,success,busy,goal,cap=c.execute("SELECT docking_calls,docking_successes,inflight,target,cap FROM stats").fetchone()
            gate_epoch,gate_limit=c.execute("SELECT epoch,success_limit FROM epoch_gate").fetchone()
            if gate_limit<goal and success+busy>=gate_limit:
                c.execute("UPDATE epoch_gate SET stops=stops+1")
                c.execute("UPDATE stats SET budget_blocked_requests=budget_blocked_requests+1")
                c.execute("COMMIT");raise DockingBudgetExhausted("Epoch quota reached: %d/%d; global budget preserved"%(gate_epoch,gate_limit))
            if success>=goal or (calls>=cap and busy==0):
                c.execute("UPDATE stats SET budget_blocked_requests=budget_blocked_requests+1")
                c.execute("COMMIT");raise DockingBudgetExhausted("Shared evaluation finished")
            if old and old[0] is not None:
                c.execute("UPDATE stats SET cache_hits=cache_hits+1")
                c.execute("INSERT OR IGNORE INTO observations VALUES(?,?)",(self.owner,key))
                c.execute("COMMIT");return json.loads(old[0])
            if old or (valid and (success+busy>=goal or calls>=cap)):
                c.execute("COMMIT");time.sleep(.05);continue
            c.execute("INSERT INTO scores VALUES(?,?,?,NULL,NULL)",(key,self.owner,int(valid)))
            if valid:c.execute("UPDATE stats SET docking_calls=docking_calls+1,inflight=inflight+1")
            c.execute("COMMIT")
            break
        record=self.local.score(smiles if valid else None)
        if not valid:
            record['input_smiles']=smiles;record['invalid_reason']=identity['invalid_reason'];record['error']=identity['invalid_reason']
        record["parallel_tree"]=self.owner
        record["epoch_at_reserve"]=gate_epoch
        record["epoch_limit_at_reserve"]=gate_limit
        c.execute("BEGIN IMMEDIATE")
        try:
            success_index=c.execute("SELECT docking_successes+1 FROM stats").fetchone()[0] if valid and record["status"]=="ok" else None
            record["success_index"]=success_index
            record["calls_at_commit"]=c.execute("SELECT docking_calls FROM stats").fetchone()[0]
            if valid:
                c.execute("UPDATE stats SET inflight=inflight-1,docking_successes=docking_successes+?",(int(record["status"]=="ok"),))
            if self.tree_probe:
                detail=self.tree_probe()
                c.execute("UPDATE tree_states SET state='active',detail=? WHERE owner=?",(json.dumps(detail),self.owner))
            names=[x[1] for x in c.execute("PRAGMA table_info(stats)")]
            current=dict(zip(names,c.execute("SELECT * FROM stats").fetchone()))
            current["completed_failed_calls"]=current["docking_calls"]-current["inflight"]-current["docking_successes"]
            record["checkpoint_stats"]=current
            if success_index in (128,3000,6000,12000):
                record["tree_progress_at_commit"]=[{"owner":o,"state":st,"last_observed":json.loads(d)} for o,st,d in c.execute("SELECT * FROM tree_states")]
            c.execute("UPDATE scores SET record=?,success_index=? WHERE key=?",(json.dumps(record,allow_nan=False),success_index,key))
            if success_index is not None:
                trace=validate_trace_context(self.trace_context(),self.owner)
                c.execute("INSERT INTO successful_traces VALUES(?,?,?,?,?,?)",
                    (key,success_index,self.owner,json.dumps(trace,sort_keys=True,allow_nan=False),
                     digest(trace),digest(record)))
            c.execute("INSERT OR IGNORE INTO observations VALUES(?,?)",(self.owner,key))
            c.execute("COMMIT")
        except BaseException:
            c.rollback()
            raise
        return record

def release_failed_owner(db,owner,error):
    c=connect(db);c.execute("BEGIN IMMEDIATE")
    pending=c.execute("SELECT key,valid FROM scores WHERE owner=? AND record IS NULL",(owner,)).fetchall()
    for key,valid in pending:
        row={"smiles":key if valid else None,"input_smiles":None,"status":"docking_failed" if valid else "invalid",
             "activity":None,"docking_affinity":None,"qed":None,"sa_raw":None,"sa_desirability":None,
             "objectives":None,"search_reward":-2.0,"error":error,"parallel_tree":owner}
        c.execute("UPDATE scores SET record=? WHERE key=?",(json.dumps(row),key))
        if valid:c.execute("UPDATE stats SET inflight=inflight-1")
    c.execute("COMMIT");c.close()


def validate_trace_context(value,owner):
    """Typed trace only: decoding and first-score chemistry are independently checked."""
    if not isinstance(value,dict):raise ValueError("O3 trace context must be a dictionary")
    trace=copy.deepcopy(value)
    required=("owner","tree_id","batch_id","node_id","call_id","kind","tokens","sentence","has_eos","at_length_cap")
    if any(k not in trace for k in required):raise ValueError("O3 trace context missing fields")
    if trace["owner"]!=owner or not isinstance(owner,str) or not owner:
        raise ValueError("O3 trace owner differs from scoring reservation")
    for k in ("tree_id","batch_id"):
        if type(trace[k]) is not int or trace[k]<0:raise ValueError("O3 trace integer field: "+k)
    if owner.rsplit(":",1)[-1]!=str(trace["tree_id"]):
        raise ValueError("O3 trace tree differs from reservation owner")
    if not isinstance(trace["node_id"],str) or not trace["node_id"]:
        raise ValueError("O3 trace needs node identity")
    if not isinstance(trace["call_id"],(str,int)) or isinstance(trace["call_id"],bool):
        raise ValueError("O3 trace needs ledger call identity")
    if trace["kind"] not in ("rollout","terminal"):raise ValueError("O3 trace kind")
    tokens=trace["tokens"]
    if type(tokens) is not list or not tokens or any(type(t) is not int or t<0 for t in tokens):
        raise ValueError("O3 trace needs actual integer tokens")
    if not isinstance(trace["sentence"],str) or not trace["sentence"]:
        raise ValueError("O3 trace needs actual decoded sentence")
    if any(type(trace[k]) is not bool for k in ("has_eos","at_length_cap")):
        raise ValueError("O3 trace flags must be booleans")
    digest(trace)
    return trace

def trace_rows(conn,cutoff):
    """Join immutable first commits using only their fixed successful index cutoff.

    A read transaction sees matching score and trace atomically. Any missing or
    changed first trace is a data-integrity error, never a silently dropped label.
    """
    if type(cutoff) is not int or cutoff<0:raise ValueError("O3 cutoff must be nonnegative integer")
    rows=conn.execute(
        "SELECT s.key,s.success_index,s.owner,s.valid,s.record,"
        "t.owner,t.trace_json,t.trace_sha256,t.record_sha256,t.success_index "
        "FROM scores s LEFT JOIN successful_traces t ON s.key=t.key "
        "WHERE s.success_index IS NOT NULL AND s.success_index<=? ORDER BY s.success_index",
        (cutoff,)).fetchall()
    out=[]
    for key,index,owner,valid,raw,towner,traw,tsha,rsha,tindex in rows:
        if valid!=1 or index!=tindex or owner!=towner or traw is None:
            raise ValueError("O3 first successful score/trace join mismatch")
        record=json.loads(raw,parse_constant=lambda x:(_ for _ in ()).throw(ValueError("Nonfinite JSON")))
        trace=json.loads(traw,parse_constant=lambda x:(_ for _ in ()).throw(ValueError("Nonfinite JSON")))
        if digest(record)!=rsha or digest(trace)!=tsha:
            raise ValueError("O3 score/trace content hash changed")
        validate_trace_context(trace,owner)
        if (record.get("status")!="ok" or record.get("smiles")!=key
                or record.get("success_index")!=index or record.get("parallel_tree")!=owner):
            raise ValueError("O3 true scored record identity mismatch")
        out.append({"key":key,"success_index":index,"owner":owner,"trace":trace,
                    "trace_sha256":tsha,"record":record,"record_sha256":rsha})
    if [r["success_index"] for r in out]!=list(range(1,len(out)+1)):
        raise ValueError("O3 successful index inventory is incomplete")
    return out

def gate_snapshot(db):
 c=connect(db)
 try:
  row=c.execute("SELECT epoch,success_limit,stops FROM epoch_gate").fetchone()
  return dict(epoch=row[0],success_limit=row[1],stops=row[2])
 finally:c.close()
def advance_epoch(db,expected_epoch,expected_limit,new_limit,active_count):
 """Only coordinator; exact no-inflight/no-active barrier, never reset stats."""
 c=connect(db)
 try:
  c.execute("BEGIN IMMEDIATE")
  calls,success,busy,target=c.execute("SELECT docking_calls,docking_successes,inflight,target FROM stats").fetchone()
  epoch,limit,stops=c.execute("SELECT epoch,success_limit,stops FROM epoch_gate").fetchone()
  if type(active_count) is not int or active_count!=0 or busy!=0 or success!=limit or epoch!=expected_epoch or limit!=expected_limit or not limit<new_limit<=target:
   raise ValueError("Unsafe epoch advance; preserve reservations and counters")
  c.execute("UPDATE epoch_gate SET epoch=epoch+1,success_limit=?",(new_limit,))
  c.execute("COMMIT")
  return dict(previous_epoch=epoch,epoch=epoch+1,cutoff=limit,new_limit=new_limit,calls=calls,success=success,inflight=busy,active_roots=active_count,stops=stops)
 except BaseException:c.rollback();raise
 finally:c.close()
