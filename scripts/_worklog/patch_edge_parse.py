"""Patch the edge driver for this trtexec's output format and multi-percentile reporting."""
import io

p = r"D:\Harness\pqqp-overlap\edge_bundle\edge_run.py"
s = io.open(p, encoding="utf-8").read()

old_pat = '''PATTERNS = {
    "latency": re.compile(r"Latency: min = ([\\d.]+) ms, max = ([\\d.]+) ms, mean = ([\\d.]+) ms, "
                          r"median = ([\\d.]+) ms, percentile\\(99\\) = ([\\d.]+) ms"),
    "throughput": re.compile(r"Throughput: ([\\d.]+) qps"),
}'''
new_pat = '''LAT = re.compile(r"Latency: min = ([\\d.]+) ms, max = ([\\d.]+) ms, mean = ([\\d.]+) ms, "
                 r"median = ([\\d.]+) ms")
PCT = re.compile(r"percentile\\(([\\d.]+)%\\) = ([\\d.]+) ms")
THR = re.compile(r"Throughput: ([\\d.]+) qps")'''
assert old_pat in s, "pattern block not found"
s = s.replace(old_pat, new_pat, 1)

old_run = '''        "--noDataTransfers", "--percentile=99",'''
new_run = '''        "--noDataTransfers", "--percentile=50,95,99,99.9",'''
assert old_run in s
s = s.replace(old_run, new_run, 1)

old_parse = '''    txt = r.stdout + r.stderr
    lat = PATTERNS["latency"].search(txt)
    thr = PATTERNS["throughput"].search(txt)
    if not lat:
        return {"error": txt[-400:]}
    lo, hi, mean, med, p99 = (float(x) for x in lat.groups())
    return {
        "min_ms": lo, "max_ms": hi, "mean_ms": mean, "p50_ms": med, "p99_ms": p99,
        "throughput_qps": float(thr.group(1)) if thr else None,
        "est_p99_src": "trtexec percentile(99) over the timed iterations",
    }'''
new_parse = '''    txt = r.stdout + r.stderr
    lat = LAT.search(txt)
    if not lat:
        return {"error": txt[-400:]}
    lo, hi, mean, med = (float(x) for x in lat.groups())
    pcts = {f"p{k}_ms": float(v) for k, v in PCT.findall(txt.split("Latency:")[1].split("\\n")[0])}
    thr = THR.search(txt)
    rec = {"min_ms": lo, "max_ms": hi, "mean_ms": mean, "p50_ms": med}
    rec.update(pcts)
    rec["throughput_qps"] = float(thr.group(1)) if thr else None
    rec["source"] = "trtexec percentiles over the timed iterations"
    return rec'''
assert old_parse in s, "parse block not found"
s = s.replace(old_parse, new_parse, 1)

s = s.replace('print(f"{arch:4s} {prec:5s} p50={rec[\'p50_ms\']:8.3f} p99={rec[\'p99_ms\']:8.3f} "\n'
              '                          f"max={rec[\'max_ms\']:8.3f} qps={rec[\'throughput_qps\']}")',
              'print(f"{arch:4s} {prec:5s} p50={rec.get(\'p50_ms\',0):8.3f} p99={rec.get(\'p99_ms\',0):8.3f} "\n'
              '                          f"max={rec.get(\'max_ms\',0):8.3f} qps={rec.get(\'throughput_qps\')}")')

io.open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched edge_run.py")
