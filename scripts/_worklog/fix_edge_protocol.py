"""按代码实际情况重写 §3.6 的边缘测量协议（两套协议分开写）。"""
import io

P = r"D:\Harness\pqqp-overlap\docs\paper\01-draft.md"
s = io.open(P, encoding="utf-8").read()

start = s.find("**Edge.**")
if start < 0:
    raise SystemExit("Edge paragraph not found")
end = s.find("\n\n", start)

NEW = """**Edge.** Two distinct protocols are used, and we report them separately because they answer different questions.

*Latency and power (Table 4).* 200 timed iterations after 30 warm-up iterations; board power and temperature are
sampled by `tegrastats` at 5 Hz (200 ms) during a 30 s sustained segment, giving about 140 samples per precision.

*Thermal soak (reported separately in §4.6).* A second script runs a 600 s continuous segment with `tegrastats` at
2 Hz (500 ms), which characterises drift and throttling rather than steady-state throughput.

Both protocols are implemented in separate scripts, and the manuscript reports which numbers come from which: the
energy figures in Table 4 come from the 30 s segment, while the temperature and frequency figures come from the
600 s soak."""

s = s[:start] + NEW + s[end:]
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("§3.6 rewritten; first 120 chars:", NEW[:120])
