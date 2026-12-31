"""Train-only packed-token profile; no SQL/RDKit/models or held-out arrays.

Formal use requires Slurm compute, completed full source/raw audit, the received
copy receipt, and an upstream controller that verified every bundle SHA and its
exact file set. Profile verifies small gates and rehashes only four TRAIN arrays.
profile_arrays is pure finite-test logic, not a production readiness certificate.
"""
import argparse, hashlib, json, operator, os, sys, time, uuid
from datetime import datetime, timezone
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np
PAD, BOS, EOS, UNK, SEP = 0, 1, 2, 11, 13
VOCAB_SIZE, MAX_TOKENS, VIEW_SEED = 700, 1024, 20261009
DTYPES = {"tokens.u16":"<u2","offsets.u64":"<u8","mother_index.u32":"<u4","view_index.u8":"u1"}
TOKEN_FORMAT = {
 "tokens.u16":"little endian uint16 token IDs",
 "offsets.u64":"little endian uint64, token element offsets, Nviews+1, starts0",
 "mother_index.u32":"little endian uint32 catalog_id per view",
 "view_index.u8":"uint8, 0 canonical,1..3 augmented",
}

def require(condition, message):
 if not condition: raise ValueError(message)

def integer(value, name, minimum=0):
 require(not isinstance(value,(bool,np.bool_)),name+" cannot be boolean")
 try: result=int(operator.index(value))
 except TypeError: raise ValueError(name+" must be an integer")
 require(result>=minimum,name+" below minimum")
 return result

def is_sha(value):
 return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)

def sha256_file(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for b in iter(lambda:f.read(4*1024*1024),b""): h.update(b)
 return h.hexdigest()

def read_object(path):
 with Path(path).open("rt",encoding="utf-8") as f: obj=json.load(f)
 require(isinstance(obj,dict),"JSON control must be an object")
 return obj

def safe_file(root, relative):
 require(isinstance(relative,str),"relative file path must be text")
 rel=Path(relative)
 require(not rel.is_absolute() and ".." not in rel.parts,"unsafe relative file path")
 path=root/rel
 require(path.is_file() and not path.is_symlink(),"missing/nonregular file: "+relative)
 require(root in path.resolve().parents,"file escapes data root")
 for parent in path.parents:
  if parent==root: break
  require(not parent.is_symlink(),"symlink parent in data path")
 return path

def counts(record,location):
 result={k:integer(record[k],location+"."+k,1) for k in ("mothers","views","tokens")}
 require(result["mothers"]<=result["views"]<=4*result["mothers"],"view count outside mother policy")
 return result

def categories(vocabulary):
 # EXACT lexical category definitions in train_native.py; not structural counts.
 return {"all":list(range(len(vocabulary))),
 "port":[i for i,t in enumerate(vocabulary) if t.startswith("[PORT_")],
 "stereo":[i for i,t in enumerate(vocabulary) if "@" in t or t in ("/","\\")],
 "bond":[i for i,t in enumerate(vocabulary) if t in ("-","=","#",":","/","\\")],
 "boundary":[SEP,EOS],"eos":[EOS]}

def view_phases(catalog_ids, view_counts, seed):
 """Same SplitMix64 mapping as frozen data_module.MolecularViews."""
 seed=integer(seed,"view_seed")
 require(seed<1<<64,"view seed exceeds uint64")
 x=np.asarray(catalog_ids,dtype=np.uint64)^np.uint64(seed)
 with np.errstate(over="ignore"):
  x=x+np.uint64(0x9E3779B97F4A7C15)
  x=(x^(x>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
  x=(x^(x>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
 x=x^(x>>np.uint64(31))
 return np.asarray(x%np.asarray(view_counts,dtype=np.uint64),dtype=np.int64)

def histogram_summary(hist):
 ordered=sorted((int(k),int(v)) for k,v in hist.items() if v); n=sum(v for _,v in ordered)
 require(n>0,"empty length histogram")
 result={"min":ordered[0][0],"max":ordered[-1][0],"count":n,
 "quantile_method":"nearest observed rank: ceil(p*N)"}
 for label,num,den in (("p50",1,2),("p90",9,10),("p95",19,20),("p99",99,100)):
  threshold=(num*n+den-1)//den; cumulative=0
  for length,count in ordered:
   cumulative+=count
   if cumulative>=threshold: result[label]=length; break
 return result

def profile_arrays(tokens,offsets,mother_index,view_index,vocabulary,
                   expected_mothers=None,view_seed=VIEW_SEED,chunk_tokens=1048576):
 """Pure logic for tiny fixtures; never certifies source/copy readiness."""
 require(isinstance(vocabulary,list) and len(vocabulary)==VOCAB_SIZE,"fixed 700 vocabulary required")
 require(all(isinstance(t,str) for t in vocabulary) and len(set(vocabulary))==VOCAB_SIZE,
         "duplicate/nontext vocabulary entries")
 for i,t in ((PAD,"[PAD]"),(BOS,"[BOS]"),(EOS,"[EOS]"),(UNK,"[UNK]"),(SEP,"[SEP]")):
  require(vocabulary[i]==t,"special token identity changed")
 require(vocabulary[591:655]==["[PORT_%d]"%i for i in range(1,65)],"atomic PORT IDs changed")
 arrays={"tokens.u16":tokens,"offsets.u64":offsets,"mother_index.u32":mother_index,"view_index.u8":view_index}
 for name,arr in arrays.items():
  require(isinstance(arr,np.ndarray) and arr.ndim==1,"one-dimensional packed array required: "+name)
  require(arr.dtype==np.dtype(DTYPES[name]),"packed dtype/endianness mismatch: "+name)
 nt,nv=len(tokens),len(mother_index)
 require(nv>0 and nt>0 and len(offsets)==nv+1 and len(view_index)==nv,"array cardinality mismatch")
 require(int(offsets[0])==0 and int(offsets[-1])==nt,"offsets must be TOKEN ELEMENT units, not bytes")
 lengths=np.diff(offsets)
 require(np.all(lengths>=4) and np.all(lengths<=MAX_TOKENS),"view outside 4..1024; refuse truncation")
 require(np.all(mother_index>0) and np.all(mother_index[1:]>=mother_index[:-1]),
         "positive grouped catalog IDs required; noncontinuous IDs are allowed")
 starts=np.r_[np.int64(0),np.flatnonzero(mother_index[1:]!=mother_index[:-1])+1]
 per_mother=np.diff(np.r_[starts,np.int64(nv)]).astype(np.int64); nm=len(starts)
 if expected_mothers is not None:
  require(nm==integer(expected_mothers,"expected_mothers",1),"packed mother count mismatch")
 require(np.all((per_mother>=1)&(per_mother<=4)),"actual views per mother outside 1..4")
 for begin in range(0,nv,262144):
  end=min(nv,begin+262144); rows=np.arange(begin,end,dtype=np.int64)
  own=np.searchsorted(starts,rows,side="right")-1
  require(np.array_equal(view_index[begin:end],rows-starts[own]),"canonical0 and augmentation1..3 order changed")
 left,right=offsets[:-1].astype(np.int64),offsets[1:].astype(np.int64)
 require(np.all(tokens[left]==BOS) and np.all(tokens[right-1]==EOS),"BOS/true EOS boundary absent")
 require(np.all(tokens[right-2]==SEP),"final fragment SEP absent")
 freq=np.zeros(VOCAB_SIZE,dtype=np.int64); chunk_tokens=integer(chunk_tokens,"chunk_tokens",1)
 for begin in range(0,nt,chunk_tokens):
  a=np.asarray(tokens[begin:min(nt,begin+chunk_tokens)])
  require(int(a.max())<VOCAB_SIZE,"out-of-vocabulary token ID")
  freq+=np.bincount(a.astype(np.int64),minlength=VOCAB_SIZE)
 require(freq[PAD]==0 and freq[UNK]==0,"PAD/UNK present in complete training data")
 require(freq[BOS]==nv and freq[EOS]==nv,"duplicated/interior BOS or EOS")
 controls={"[PAD]","[ANS]","[RB]","[HD]","[HA]","[AR]","[logp]","[tpsa]","[NUM]","[UNK]","[CLS]","[MASK]"}
 require(not np.any(freq[[i for i,t in enumerate(vocabulary) if t in controls]]),"nonmolecular control token")
 supervised=freq.copy(); supervised[BOS]-=nv
 require(int(supervised.sum())==nt-nv,"supervised next-token count mismatch")
 hist=np.bincount(lengths.astype(np.int64),minlength=MAX_TOKENS+1)
 histogram={str(i):int(v) for i,v in enumerate(hist) if v}
 cats=categories(vocabulary)
 view_totals={}
 for vi in range(4):
  mask=view_index==vi; number=int(mask.sum()); total=int(lengths[mask].sum(dtype=np.uint64))
  view_totals[str(vi)]={"views":number,"sequence_tokens_including_BOS":total,
                       "supervised_next_tokens_including_EOS":total-number}
 ids=mother_index[starts].astype(np.uint64); phases=view_phases(ids,per_mother,view_seed); epochs=[]
 for epoch in range(12):
  selected=starts+(phases+epoch)%per_mother; ls=lengths[selected]; total=int(ls.sum(dtype=np.uint64))
  ehist=np.bincount(ls.astype(np.int64),minlength=MAX_TOKENS+1)
  epochs.append({"epoch_number":epoch+1,"data_loader_epoch_index":epoch,"mothers":nm,"views":nm,
  "sequence_tokens_including_BOS":total,"supervised_next_tokens_including_EOS":total-nm,
  "selected_view_index_counts":{str(i):int(np.sum(view_index[selected]==i)) for i in range(4)},
  "complete_sequence_lengths":histogram_summary({str(i):int(v) for i,v in enumerate(ehist) if v})})
 period=sum(e["supervised_next_tokens_including_EOS"] for e in epochs)
 # Independent full-cycle accounting: each n-view molecule repeats each view12/n times.
 reference=0
 for n in range(1,5):
  selected_starts=starts[per_mother==n]
  for j in range(n):
   reference+=(int(lengths[selected_starts+j].sum(dtype=np.uint64))-len(selected_starts))*(12//n)
 require(period==reference,"12-epoch cycle accounting mismatch")
 registered_budgets={}
 for nepoch in (12,32):
  full,remainder=divmod(nepoch,12)
  seqtokens=full*sum(e["sequence_tokens_including_BOS"] for e in epochs)+sum(e["sequence_tokens_including_BOS"] for e in epochs[:remainder])
  supervised_tokens=full*period+sum(e["supervised_next_tokens_including_EOS"] for e in epochs[:remainder])
  registered_budgets[str(nepoch)]={"epochs":nepoch,"processed_real_mothers":nm*nepoch,
   "sequence_tokens_including_BOS":seqtokens,"supervised_next_tokens_including_EOS":supervised_tokens,
   "global_real_mothers_per_normal_update":192,"updates_per_epoch":(nm+191)//192,
   "updates_total":nepoch*((nm+191)//192),"last_update_real_mothers":((nm-1)%192)+1,
   "last_update_remaining_examples_have_weight":0,"early_stopping_can_shorten_maximum_budget":True}
 return {"mothers":nm,"actual_distinct_legal_views":nv,
 "actual_views_per_mother_counts":{str(n):int(np.sum(per_mother==n)) for n in range(1,5)},
 "catalog_id":{"minimum":int(ids.min()),"maximum":int(ids.max()),"noncontinuous_ids_allowed":True,"grouped_monotonic":True},
 "stored_sequence_tokens_including_BOS":nt,"stored_supervised_next_tokens_including_EOS":nt-nv,
 "complete_sequence_lengths":histogram_summary(histogram),"complete_sequence_length_histogram":histogram,
 "per_view_index":view_totals,
 "registered_12_and_32_epoch_token_budgets":registered_budgets,
 "packed_layout":{"header":False,"offset_units":"token ELEMENTS, not bytes","tokens":"little endian uint16",
 "offsets":"little endian uint64 with Nviews+1 entries, first0,lastNtokens","mother_index":"little endian uint32 noncontinuous catalog ID",
 "view_index":"uint8 grouped canonical0 then augmentation1..3","PAD_only_added_after_loading_for_batching":True},
 "token_frequency":{"scope":"all stored legal TRAIN views, not independently weighted mothers",
 "ordered_vocabulary":vocabulary,"stored_700_ID_counts":[int(x) for x in freq],
 "supervised_700_ID_counts":[int(x) for x in supervised],"observed_IDs":int(np.count_nonzero(freq))},
 "supervised_category_counts":{k:int(supervised[v].sum()) for k,v in cats.items()},
 "supervised_category_IDs":cats,
 "category_note":"Same as trainer. Slash/backslash overlap bond and stereo. Lexical supervised tokens, not unique chemical bonds or stereocenters.",
 "view_rotation":{"seed":integer(view_seed,"view_seed"),"algorithm":"SplitMix64(catalog_id xor seed), (phase+zero_based_epoch)%actual_view_count",
 "mother_equal_loss":"mean valid next-token NLL per selected molecule, then equal mean over real mothers",
 "one_complete_view_per_mother_per_epoch":True,"first_four_epochs":epochs[:4],"full_12_epoch_view_cycle":epochs,
 "supervised_next_tokens_per_12_epoch_cycle":period,
 "four_epoch_caveat":"Four-view molecules cover all views once in4epochs; three-view molecules repeat one. A12epoch cycle balances all1..4view counts."},
 "context_guard":{"maximum_complete_sequence_tokens":MAX_TOKENS,
 "maximum_actual_next_token_input_positions":int(lengths.max())-1,"stored_BOS_EOS_are_in_length":True,
 "truncation":False,"longest_view_fits_registered_context":True}}

def ready_train(root,receipt_path):
 """Check small bound controls, never source SDF or held-out payload arrays."""
 require(root.is_dir() and not root.is_symlink(),"data root must be a real directory")
 complete_path=safe_file(root,"DATA_PREPARATION_COMPLETED.json"); complete=read_object(complete_path)
 require(complete.get("passed") is True and complete.get("ready_for_training_dataset") is True,"full preparation not ready")
 require(complete.get("dataset_manifest")=="DATASET.json" and complete.get("raw_audit")=="reports/DATASET_RAW_AUDIT.json","completion paths changed")
 names=("DATASET.json","reports/DATASET_RAW_AUDIT.json","BUILD_SCHEMA.json","VOCAB.json",
        "BUILD_COMPLETED.json","SOURCE_COMPLETE.json","SOURCE_MANIFEST.json")
 control={n:read_object(safe_file(root,n)) for n in names}
 hashes={n:sha256_file(safe_file(root,n)) for n in names}
 data,audit=control["DATASET.json"],control["reports/DATASET_RAW_AUDIT.json"]
 require(complete.get("dataset_manifest_sha256")==hashes["DATASET.json"] and complete.get("raw_audit_sha256")==hashes["reports/DATASET_RAW_AUDIT.json"],"completion SHA binding failed")
 require(audit.get("passed") is True and audit.get("ready_for_training_dataset") is True,"full independent raw audit missing")
 require(control["BUILD_COMPLETED.json"].get("passed") is True and control["BUILD_COMPLETED.json"].get("dataset_sha256")==hashes["DATASET.json"],"build manifest binding failed")
 schema=control["BUILD_SCHEMA.json"]
 require(schema.get("token_format")==TOKEN_FORMAT and schema.get("mother_index_semantics")=="catalog_id" and schema.get("indices_may_be_noncontinuous") is True,"producer packed layout changed")
 source=control["SOURCE_COMPLETE.json"]
 require(source.get("official_checksum_passed") is True and source.get("source_manifest_sha256")==hashes["SOURCE_MANIFEST.json"],"official source checksum gate missing")
 for name in names:
  if name=="reports/DATASET_RAW_AUDIT.json": continue
  require(audit.get("bindings",{}).get(name)==hashes[name],"raw audit control binding failed: "+name)
 vocab=control["VOCAB.json"]
 require(data.get("vocab_size")==VOCAB_SIZE and vocab.get("vocab_size")==VOCAB_SIZE and data.get("vocab_sha256")==hashes["VOCAB.json"],"fixed700 vocabulary binding failed")
 expected=counts(data["splits"]["train"],"manifest.train")
 require(expected["mothers"]==1000000,"formal profile requires exactly1M TRAIN mothers")
 require(counts(complete["splits"]["train"],"completion.train")==expected and counts(audit["dataset"]["train"],"audit.train")==expected and audit["split_counts"]["train"]==expected["mothers"],"TRAIN count bindings differ")
 receipt_path=Path(receipt_path)
 require(receipt_path.is_file() and not receipt_path.is_symlink(),"received-ready receipt missing/nonregular")
 receipt=read_object(receipt_path); receipt_sha=sha256_file(receipt_path)
 require(receipt.get("passed") is True and receipt.get("submission_node")=="login2","copy receipt is not ready on login2")
 require(receipt.get("data_root")==str(root) and receipt.get("source_chemical_raw_audit_sha256")==hashes["reports/DATASET_RAW_AUDIT.json"],"receipt root/rawaudit binding failed")
 require(isinstance(receipt.get("job_id"),str) and bool(receipt["job_id"]) and is_sha(receipt.get("bundle_sha256")),"receipt job/bundle binding missing")
 require(receipt.get("no_model_training_started") is True,"copy receipt semantics changed")
 require(counts(receipt["counts"]["train"],"receipt.train")==expected,"receipt TRAIN count mismatch")
 hashes["TRANSFER_BUNDLE.json"]=sha256_file(safe_file(root,"TRANSFER_BUNDLE.json"))
 require(receipt["bundle_sha256"]==hashes["TRANSFER_BUNDLE.json"],"receipt actual copied bundle SHA binding failed")
 files=data["splits"]["train"].get("files")
 require(isinstance(files,dict) and set(DTYPES).issubset(files) and "mothers.jsonl.gz" in files,"TRAIN file manifest incomplete")
 directory=root/"dataset"/"train"
 require(directory.is_dir() and not directory.is_symlink(),"TRAIN directory missing/nonregular")
 present=set()
 for p in directory.iterdir():
  require(p.is_file() and not p.is_symlink(),"nonregular TRAIN payload")
  present.add(p.name)
 require(present==set(files),"TRAIN exact file set mismatch")
 audited={}
 for rec in audit["dataset"]["train"].get("files",[]):
  name=Path(rec["path"]).name
  require(rec["path"]=="dataset/train/"+name and name not in audited,"unsafe/duplicate audited TRAIN path")
  audited[name]={"bytes":rec["bytes"],"sha256":rec["sha256"]}
 # Raw auditor checks mothers metadata separately against catalog, not in files[].
 require(audited=={n:r for n,r in files.items() if n!="mothers.jsonl.gz"},"TRAIN binary/view manifest not raw-audit bound")
 for name,rec in files.items():
  require(Path(name).name==name and isinstance(rec,dict) and is_sha(rec.get("sha256")),"unsafe/malformed TRAIN manifest file")
  require(safe_file(root,"dataset/train/"+name).stat().st_size==integer(rec["bytes"],"bytes",1),"TRAIN file size differs: "+name)
 sizes={"tokens.u16":2*expected["tokens"],"offsets.u64":8*(expected["views"]+1),
        "mother_index.u32":4*expected["views"],"view_index.u8":expected["views"]}
 for name,size in sizes.items(): require(files[name]["bytes"]==size,"packed dtype byte size differs: "+name)
 hashes["DATA_PREPARATION_COMPLETED.json"]=sha256_file(complete_path)
 hashes["received_ready"]={"path":str(receipt_path),"sha256":receipt_sha,"bundle_sha256":receipt["bundle_sha256"],"job_id":receipt["job_id"],"submission_node":"login2"}
 return expected,vocab["tokens"],files,hashes

def exclusive_json(path,document):
 path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
 require(not path.is_symlink(),"output is a symlink")
 tmp=path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
 encoded=(json.dumps(document,indent=2,allow_nan=False)+"\n").encode("utf-8")
 try:
  with tmp.open("xb") as f: f.write(encoded); f.flush(); os.fsync(f.fileno())
  os.link(str(tmp),str(path))
 finally:
  if tmp.exists(): tmp.unlink()
 return hashlib.sha256(encoded).hexdigest()

def build_train_profile(data_root,output,received_ready,view_seed=VIEW_SEED):
 """Formal Slurm-only entrypoint. output is a new TRAIN_PROFILE.json FILE."""
 require(bool(os.environ.get("SLURM_JOB_ID")),"formal profile only in Slurm compute; never login/HF")
 require(received_ready is not None,"formal --received-ready is required")
 root=Path(data_root).resolve(); output=Path(output).absolute()
 require(root not in output.resolve().parents and output.resolve()!=root,"cannot write profile inside immutable data")
 start=time.monotonic(); expected,vocab,files,bindings=ready_train(root,received_ready)
 arrays={}; stamps={}; actual={}
 try:
  for name,dtype in DTYPES.items():
   path=safe_file(root,"dataset/train/"+name); st=path.stat(); stamps[name]=(st.st_size,st.st_mtime_ns)
   actual[name]=sha256_file(path)
   require(actual[name]==files[name]["sha256"],"copied TRAIN binary SHA differs: "+name)
   arrays[name]=np.memmap(path,dtype=dtype,mode="r")
  result=profile_arrays(arrays["tokens.u16"],arrays["offsets.u64"],arrays["mother_index.u32"],arrays["view_index.u8"],vocab,expected["mothers"],view_seed)
  require(result["actual_distinct_legal_views"]==expected["views"] and result["stored_sequence_tokens_including_BOS"]==expected["tokens"],"profile/manifest count mismatch")
  for name in DTYPES:
   st=safe_file(root,"dataset/train/"+name).stat()
   require((st.st_size,st.st_mtime_ns)==stamps[name],"TRAIN binary changed during profile")
  for name,binding in bindings.items():
   if name=="received_ready": require(sha256_file(binding["path"])==binding["sha256"],"receipt changed during profile")
   else: require(sha256_file(safe_file(root,name))==binding,"control changed during profile: "+name)
  result.update({"created_utc":datetime.now(timezone.utc).isoformat(),"schema":"StereoLinkGPT-native-v1.train-profile.v1","passed":True,
  "scope":"TRAIN token/length/accounting only; chemistry audited upstream","data_root":str(root),"split":"train",
  "slurm_job_id":str(os.environ["SLURM_JOB_ID"]),"profile_code_sha256":sha256_file(__file__),"bindings":bindings,
  "train_binary_files":{n:{"bytes":files[n]["bytes"],"sha256":actual[n],"dtype":DTYPES[n]} for n in DTYPES},
  "train_metadata_binding":{"path":"dataset/train/mothers.jsonl.gz","bytes":files["mothers.jsonl.gz"]["bytes"],"sha256":files["mothers.jsonl.gz"]["sha256"],"content_checks":"upstream full chemical raw audit and full bundle SHA, no reparse here"},
  "limits":{"heldout_arrays_read":0,"SQL_reads":0,"RDKit_calls":0,"model_or_optimizer_steps":0,"source_chemical_audit_repeated":False,
  "controller_all_bundle_SHA_exact_fileset_required":True,"architecture_or_LR_selected_by_profile":False,"data_filtered_or_modified":False},
  "registered_model_guard":{"parameter_count":38906368,"layers":12,"width":512,"heads":8,"ffn_hidden":1408,"vocab_size":700,
  "context_complete_tokens_limit":1024,"profile_does_not_mutate_fixed_configuration":True},"elapsed_seconds":time.monotonic()-start})
  digest=exclusive_json(output,result)
  return {"passed":True,"output":str(output),"sha256":digest,"mothers":result["mothers"],
          "views":result["actual_distinct_legal_views"],"maximum_sequence_tokens":result["complete_sequence_lengths"]["max"]}
 finally:
  for arr in arrays.values():
   mm=getattr(arr,"_mmap",None)
   if mm is not None: mm.close()

if __name__=="__main__":
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--data",required=True);p.add_argument("--output",required=True,help="new TRAIN_PROFILE.json file outside immutable data")
 p.add_argument("--received-ready",required=True);p.add_argument("--view-seed",type=int,default=VIEW_SEED)
 a=p.parse_args()
 print(json.dumps(build_train_profile(a.data,a.output,a.received_ready,a.view_seed),sort_keys=True))
