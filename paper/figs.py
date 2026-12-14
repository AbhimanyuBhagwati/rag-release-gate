from lib import *
import statistics as st
P = Paper("5-evals"); S, H, PO, PH, Q = P.load("simulate.json"), P.load("simulate_hot.json"), P.load("pool.json"), P.load("pool_hot.json"), P.load("questions.json")
RULES = [("any", "Block on any drop", "#8d96a3"), ("drop2", "Drop of more than 2", YELLOW), ("paired", "One pass, paired test", AQUA), ("betting", "Betting", MAGENTA), ("repeat5", "Five passes", ORANGE), ("early", "Up to five passes", BLUE)]
short = lambda n: {"same version again": "Same version again", "prompt loses its rules, same version again": "Loose bot, same version", "top 4 to top 8, same version again": "Same version again (top 8)"}.get(n, n[0].upper() + n[1:])
get = lambda X, name: next(r for r in X if r["update"] == name); same, loose, hot = S[0], S[-1], H[0]; rest = sorted(S[1:-1], key=lambda r: r["drop"]); m = lambda t: str(t).replace("-", "$-$")
# --- false alarms against caught updates
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.0), gridspec_kw=dict(width_ratios=[1.15, 1.4]))
y = range(len(RULES))[::-1]; a.barh([v + .19 for v in y], [same[k] for k, *_ in RULES], .34, color="#a9b1bc", label="Steady bot"); a.barh([v - .19 for v in y], [loose[k] for k, *_ in RULES], .34, color=RED, label="Loose bot"); a.set_yticks(list(y), [n for _, n, _ in RULES], color=INK); a.grid(axis="y", visible=False); a.spines["left"].set_visible(False)
for v, (k, *_) in zip(y, RULES): [a.text(r[k] + .8, v + d, f"{r[k]:.1f}", va="center", fontsize=7.5, zorder=5, bbox=dict(fc="white", ec="none", pad=.6)) for r, d in ((same, .19), (loose, -.19))]
a.axvline(5, color=INK, lw=.9, ls=(0, (3, 2))); a.set_title("Identical version blocked (%)"); a.set_xlim(0, 50); a.legend(loc="lower right")
bad = [r for r in rest if r["drop"] > 1]
for k, n, c in RULES[1:]: b.plot([r["drop"] for r in bad], [r[k] for r in bad], "-o", color=c, ms=4.5, mec="white", lw=2.6 if k == "early" else 1.5, label=n)
b.set_xlabel("True drop in pass rate (points)"); b.set_ylim(0, 103); b.set_xlim(2, 28); b.set_title("Worse version blocked (%)"); b.legend(loc="lower right"); fig.tight_layout(w_pad=2); P.save(fig, "rules")
# --- how noisy single questions are
n = len(PO[0]["pass"][0]); bins = lambda p: [sum(round(sum(x)) == 0 for x in p), sum(0 < sum(x) < n for x in p), sum(sum(x) == n for x in p)]; flips = {v["config"]["name"]: bins(v["pass"])[1] for v in PO}
# --- tables
rows = [f"{short(r['update'])} & " + m(f"{r['drop']:+.1f}") + "".join(f" & {r[k]:.1f}" for k, *_ in RULES) + f" & {r['betting_calls']:,.0f} & {r['early_calls']:,.0f}" for r in [same, loose] + rest]; rows.insert(2, "\\midrule")
P.table("sim", [r.replace("%", "\\%") for r in rows], "lrrrrrrrrr", "& & \\multicolumn{6}{c}{Blocked, \\% of simulated releases} & \\multicolumn{2}{c}{Mean calls}\\\\\\cmidrule(lr){3-8}\\cmidrule(lr){9-10}\nUpdate & Drop & Any & $>$2 & 1 pass & Bet & 5 passes & Up to 5 & Bet & Up to 5")
o = lambda v: f"{v:.1f}%"; ten, kw = get(S, "10% of docs missing"), get(S, "keyword search removed"); hten = get(H, "10% of docs missing"); big = get(S, "25% of docs missing")
P.num(nq=len(Q), samples=n, calls=f"{sum(len(v['pass']) for v in PO + PH) * n:,}", basePass=o(100 * PO[0]["pass_rate"]), flips=flips["baseline"], flipsHot=bins(PH[0]["pass"])[1], flipsLoose=flips["prompt loses its rules"], loosePass=o(100 * next(v for v in PO if v["config"]["name"] == "prompt loses its rules")["pass_rate"]),
    aaAny=o(same["any"]), aaTwo=o(same["drop2"]), aaPair=o(same["paired"]), aaFive=o(same["repeat5"]), aaBet=o(same["betting"]), aaEarly=o(same["early"]), loAny=o(loose["any"]), loTwo=o(loose["drop2"]), loFive=o(loose["repeat5"]), loBet=o(loose["betting"]), loEarly=o(loose["early"]), maxFA=o(max(X[k] for X in (S[0], S[-1], H[0], H[-1]) for k in ("betting", "repeat5", "early"))),
    tenDrop=f"{ten['drop']:.1f}", tenTwo=o(ten["drop2"]), tenPair=o(ten["paired"]), tenBet=o(ten["betting"]), tenFive=o(ten["repeat5"]), tenEarly=o(ten["early"]), tenCalls=f"{ten['early_calls']:,.0f}", htEarly=o(hten["early"]), htFive=o(hten["repeat5"]), htBet=o(hten["betting"]), kwDrop=f"{kw['drop']:.1f}", kwPair=o(kw["paired"]), bigDrop=f"{big['drop']:.0f}", bigEarly=f"{big['early_calls']:.0f}", bigBet=f"{big['betting_calls']:.0f}", oneBit=f"{get(S, '1-bit vectors')['drop']:.1f}", topEight=f"{-get(S, 'top 4 to top 8')['drop']:.1f}")
if (P.dir / "results/gate.jsonl").exists():
    G = [g for g in P.load("gate.jsonl") if "rule" in g]
    if len(G) >= 20:
        rows = []; A = [g for g in G if g["rule"] == "passes"]; B = [g for g in G if g["rule"] == "betting"]
        for u in dict.fromkeys(g["update"] for g in A): g = [x for x in A if x["update"] == u]; h = next(x for x in B if x["update"] == u); rows.append(f"{short(u)} & " + ", ".join(x["decision"].lower() for x in g) + " & " + ", ".join(str(x["passes"]) for x in g) + f" & {h['decision'].lower()} & {h['comparisons']}")
        P.table("gate", [r.replace("%", "\\%") for r in rows], "llllr", "& \\multicolumn{2}{c}{Up to five passes (three tries)} & \\multicolumn{2}{c}{Betting (one try)}\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nUpdate & Decisions & Passes used & Decision & Comparisons"); same3 = [g for g in A if g["update"].startswith("same")]; bad = [g for g in A if not g["update"].startswith(("same", "reworded"))]; rw = [g for g in A if g["update"].startswith("reworded")]; P.num(gateShip=sum(g["decision"] == "SHIP" for g in same3), gateSame=len(same3), gateBlock=sum(g["decision"] == "BLOCK" for g in bad), gateBad=len(bad), rwBlock=sum(g["decision"] == "BLOCK" for g in rw), rwTries=len(rw), betEv=f"{next(g for g in B if g['update'].startswith('10'))['evidence']:.1f}")
P.done()
