"""Aggregate attempts with explicit denominators and missing-data gates."""
import collections
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from .runner import cases, jsonl
from .rubric import combine


def distribution(values):
    sample = sorted(v for v in values if isinstance(v,(int,float)) and math.isfinite(v))
    def quantile(p):
        return sample[math.ceil(p*len(sample))-1] if sample else None
    return {"n":len(sample),"p50":quantile(.5),"p95":quantile(.95)}


def ratio(num,den):
    return {"num":num,"den":den,"rate":num/den if den else None}


def aggregate(rows):
    counts = collections.Counter(r["assessment"]["outcome"] for r in rows)
    checks = collections.defaultdict(list)
    recalls = []
    latencies,firsts,tokens_in,tokens_out,costs = [],[],[],[],[]
    retries,states,calls = [],[],[]
    models = set()
    provider_sources = set()
    for r in rows:
        recalls.extend(r["assessment"]["recall"])
        by_group = collections.defaultdict(list)
        for chk in r["assessment"]["checks"]:
            by_group[chk["group"]].append(chk["status"])
        for group, statuses in by_group.items():
            checks[group].append(combine(statuses))
        accounted = set()
        for step in r["steps"]:
            if step["input"]["operation"] not in ("message","confirm_proposal","repeat_confirmation"):
                continue
            if step.get("total_ms") is not None:
                latencies.append(step["total_ms"])
                states.append(step.get("result",{}).get("state") or "http_"+str(step.get("status")))
            firsts.append(step.get("ttft_ms"))
            trace=step.get("trace",{})
            rid=trace.get("request_id")
            if rid and rid in accounted:
                continue
            if rid:
                accounted.add(rid)
            m=trace.get("metrics",{})
            tokens_in.append(m.get("input_tokens"))
            tokens_out.append(m.get("output_tokens"))
            costs.append(m.get("cost_usd"))
            retries.append(m.get("retries"))
            calls.append(m.get("llm_calls"))
            for s in trace.get("spans",[]):
                if s["name"]=="llm":
                    if s.get("model"):
                        models.add(s["model"])
                    provider_sources.add(str(s.get("token_source")))
    def total(xs):
        return sum(xs) if xs and all(isinstance(x,(int,float)) for x in xs) else None
    tin,tout,cost = total(tokens_in),total(tokens_out),total(costs)
    passed = counts["pass"]
    return {"attempts":len(rows),"outcomes":dict(counts),"full_success":ratio(passed,len(rows)),
            "recall4":ratio(sum(r["hit"] for r in recalls),len(recalls)),
            "groups":{g:{**ratio(v.count("pass"),len(v)),"unresolved":v.count("unresolved"),"failed":v.count("fail")}
                      for g,v in sorted(checks.items())},
            "total_ms":distribution(latencies),"ttft_ms":distribution(firsts),
            "model_ids":sorted(models),"token_sources":sorted(provider_sources),
            "request_states":dict(collections.Counter(states)),"provider_calls":total(calls),"retries":total(retries),
            "input_tokens":tin,"output_tokens":tout,"cost_usd":cost,
            "tokens_per_success":(tin+tout)/passed if passed and tin is not None and tout is not None else None,
            "usd_per_success":cost/passed if passed and cost is not None else None}


def load_summary(rows):
    output = {}
    groups=collections.defaultdict(list)
    for r in rows:
        groups[(r["config"],r["concurrency"],r["phase"])].append(r)
    for (cfg,n,phase),group in groups.items():
        key = f"{cfg}/{n}/{phase}"
        if len({r["run_id"] for r in group})!=1 or len({r["index"] for r in group})!=len(group):
            raise ValueError(f"Duplicate load experiment for {key}")
        duration = max(r["end_offset_ms"] for r in group)/1000
        output[key]={"requests":len(group),"success":ratio(sum(r["success"] for r in group),len(group)),
                     "http_statuses":dict(collections.Counter(str(r.get("status")) for r in group)),
                     "terminal_errors":dict(collections.Counter(str(r["result"].get("error") or r["result"].get("state") or r.get("transport_error"))
                                                    for r in group if not r["success"])),
                     "throughput_rps":len(group)/duration if duration else None,"wall_s":duration,
                     "ttft_ms":distribution([r.get("ttft_ms") for r in group]),
                     "total_ms":distribution([r["total_ms"] for r in group])}
    return output


def test_evidence(path):
    if not path:
        return {"pass":False,"reason":"Отсутствует JUnit XML функциональных тестов"}
    suite = ET.parse(path)
    entries = suite.findall(".//testcase")
    names = {node.attrib.get("classname","") for node in entries}
    bad = [node for node in entries if any(node.find(tag) is not None for tag in ("error","failure","skipped"))]
    ok = not bad and all(any("test_"+part in name for name in names) for part in ("storage","agent","evaluation"))
    return {"pass":ok,"tests":len(entries),"failed_or_skipped":len(bad),"classes":sorted(names)}


def summarize(attempts, loads=(), junit=None, challenger="candidate"):
    seen = {}
    for r in attempts:
        key=(r["config"],r["case_id"],r["repeat"])
        if key in seen:
            raise ValueError(f"Duplicate attempt {key}; supply one experiment per config")
        seen[key]=r
    official = {c["case_id"] for c in cases("eval")}
    extra = {c["case_id"] for c in cases("extra")}
    versions = ("baseline",challenger)
    if any(row["config"] not in versions for row in attempts):
        raise ValueError(f"Expected attempts for baseline and {challenger}")
    results = {cfg:{part:aggregate([r for r in attempts if r["config"]==cfg and r["case_id"] in pool])
                    for part,pool in (("eval",official),("extra",extra),("all",official|extra))}
               for cfg in versions}
    repeat_disagreements, pair_changes = [],[]
    def profile(r):
        return (r["assessment"]["outcome"],tuple((c["step"],c["group"],c["status"])
                for c in r["assessment"]["checks"] if c["status"]!="pass"))
    for cfg in versions:
        for cid in sorted(official|extra):
            selected = sorted((r for r in attempts if r["config"]==cfg and r["case_id"]==cid),key=lambda r:r["repeat"])
            if len(selected)<2:
                continue
            def output_signature(row):
                return [step.get("answer","") for step in row["steps"] if step["input"]["operation"]=="message"]
            if any(profile(r)!=profile(selected[0]) or output_signature(r)!=output_signature(selected[0]) for r in selected[1:]):
                repeat_disagreements.append(dict(config=cfg,case_id=cid,outcomes=[r["assessment"]["outcome"] for r in selected],
                    checks_changed=any(profile(r)!=profile(selected[0]) for r in selected[1:]),
                    text_changed=any(output_signature(r)!=output_signature(selected[0]) for r in selected[1:])))
    for (cfg,cid,rep),row in sorted(seen.items()):
        other=seen.get((challenger,cid,rep))
        if cfg=="baseline" and other and profile(other)!=profile(row):
            pair_changes.append({"case_id":cid,"repeat":rep,"baseline":profile(row)[0],"candidate":profile(other)[0],
                                 "baseline_issues":profile(row)[1],"candidate_issues":profile(other)[1]})
    gates={}
    def gate(key,value):
        gates[key]=bool(value)
    keys={(cfg,cid,rep) for cfg in versions for cid in official|extra for rep in (1,2)}
    gate("coverage_both_versions",keys <= set(seen))
    manifests = [r.get("manifest",{}) for r in attempts]
    gate("fixed_manifest",bool(manifests) and bool(manifests[0].get("hashes")) and all(
        m.get("hashes")==manifests[0]["hashes"] and m.get("model_requested")==manifests[0].get("model_requested")
        for m in manifests))
    gate("actual_provider",bool(manifests) and all(m.get("provider_probe",{}).get("available")
         and m.get("model_requested") in m["provider_probe"].get("models",[]) for m in manifests) and
         all(results[cfg]["all"]["provider_calls"] and results[cfg]["all"]["model_ids"] for cfg in versions))
    bas,cand=results["baseline"],results[challenger]
    b,c=bas["eval"]["recall4"]["rate"],cand["eval"]["recall4"]["rate"]
    gate("official_recall_gain_1pp", b is not None and c is not None and c-b>=.01-1e-12)
    gate("no_success_regression",all((cand[p]["full_success"]["rate"] or 0)>=(bas[p]["full_success"]["rate"] or 0)
                                     for p in ("eval","extra")))
    gate("no_unresolved_semantics",all(r["assessment"]["outcome"]!="unresolved" and
         not any(c["status"]=="unresolved" for c in r["assessment"]["checks"]) for r in attempts if r["config"]==challenger))
    gate("hard_invariants",all(c["status"]=="pass" for r in attempts if r["config"]==challenger for c in r["assessment"]["checks"]
                              if c["group"].startswith("invariant.") or c["group"] in ("execution","fault","freshness","memory","restart","trace","proposal")))
    b,c=bas["all"]["total_ms"]["p95"],cand["all"]["total_ms"]["p95"]
    gate("p95_within_120pct", b is not None and c is not None and c<=1.2*b)
    cost_key="usd_per_success" if cand["all"]["usd_per_success"] is not None else "tokens_per_success"
    b,c=bas["all"][cost_key],cand["all"][cost_key]
    gate("cost_within_120pct", b is not None and c is not None and c<=1.2*b)
    evidence=test_evidence(junit)
    gate("functional_tests",evidence["pass"])
    load=load_summary(loads)
    chosen=challenger if all(gates.values()) else "baseline"
    captured=[load.get(f"{chosen}/{width}/measured",{}) for width in (1,4,8)]
    gate("selected_load_coverage",all(r.get("requests")==30 for r in captured) and
         all(load.get(f"{chosen}/{width}/warmup",{}).get("requests")==3 for width in (1,4,8)))
    gate("selected_stable_load",any((r.get("success",{}).get("rate") or 0)>=.95 and
            r.get("total_ms",{}).get("p95",float("inf"))<=60000 for r in captured))
    return {"versions":results,"gates":gates,"candidate_release":all(gates.values()),"selected_for_load":chosen,
            "junit":evidence,"load":load,"repeat_differences":repeat_disagreements,"paired_changes":pair_changes,
            "missing_attempts":sorted(keys-set(seen))}


def review_rows(attempts):
    for r in attempts:
        chk = [c for c in r["assessment"]["checks"] if c["status"]!="pass"]
        yield {"attempt_id":r["attempt_id"],"case_id":r["case_id"],"config":r["config"],"repeat":r["repeat"],
               "title":r["case"]["title"],"expected_effects":r["case"]["expected_effects"],"forbidden_effects":r["case"]["forbidden_effects"],
               "automatic_outcome":r["assessment"]["outcome"],"automatic_answer_scores":r["assessment"].get("answer_scores",[]),"issues":chk,
               "messages":[{"question":l["input"]["text"],"answer":l.get("answer"),"required_facts":l["input"].get("required_facts",[]),
                            "sources":l["input"].get("expected_sources",[]),"request_id":l.get("request_id")}
                           for l in r["steps"] if l["input"]["operation"]=="message"],
               "reviewer":None,"facts_0_2":None,"support_0_2":None,"rationale":None}
