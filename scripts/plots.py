#!/usr/bin/env python3
"""Figures for docs/experiments.md from the ablation outputs (scripts/ablate.py).

  python scripts/plots.py                # every figure whose data exists
  python scripts/plots.py --depth gt     # one depth source only

Style: white background, everything black (axes, text, lines, bars with hatching);
only markers carry colour, and every marker is one flat solid colour.
Writes docs/figures/<depth>_<name>.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ABL = os.path.join(ROOT, "out", "abl")
FIG = os.path.join(ROOT, "docs", "figures")
SEQS = ["fr1_desk", "fr1_room", "fr1_plant", "fr1_teddy", "fr1_xyz"]
PAPER = {"query": "T+S B=100 32cm (paper)", "kfrules": "1+2+3 (paper)", "kfdepth": "paper (KF only)",
         "scale": "median (paper)", "conf": "conf>=1.5", "focal": "calibrated"}
PAPER_COLOR = "#d62728"
COLORS = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#17becf", "#e377c2", "#bcbd22", "#000080"]
LINESTYLES = ["-", "--", ":", "-.", (0, (5, 1, 1, 1, 1, 1))]
HATCHES = ["", "///", "xxx", "...", "\\\\\\", "++"]
FX_TRUE = 525.0   # configs/default.yaml

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
    "text.color": "black", "legend.edgecolor": "black", "legend.facecolor": "white", "legend.framealpha": 1,
    "axes.grid": False, "font.size": 10, "lines.color": "black", "patch.edgecolor": "black",
})
for f in ["NanumGothic", "Noto Sans CJK KR", "UnDotum"]:
    from matplotlib import font_manager
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = [f, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "DejaVu Sans", "mathtext.it": "DejaVu Sans", "mathtext.default": "regular"})


def mk(ax, x, y, color, marker="o", size=8, label=None, **kw):
    """A flat single-colour marker (face = edge = color)."""
    ax.plot(x, y, linestyle="none", marker=marker, markersize=size, markerfacecolor=color,
            markeredgecolor=color, color=color, alpha=1, label=label, **kw)


def logy(ax):
    """Log y-axis with plain decimal tick labels (no mathtext minus sign)."""
    from matplotlib.ticker import FuncFormatter, LogLocator
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))


def vdir(var):
    return var.replace(" ", "_").replace("/", "-")


def load_runs(depth, exp):
    p = os.path.join(ABL, depth, exp, "runs.csv")
    if not os.path.exists(p):
        return []
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        for k, v in r.items():
            if k not in ("variant", "seq"):
                try:
                    r[k] = float(v)
                except ValueError:
                    pass
    return rows


def frames(depth, exp, var, seq, seed=0):
    p = os.path.join(ABL, depth, exp, vdir(var), f"{seq}_s{seed}", "frames.jsonl")
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def per_seq_mean(rows, var, key):
    out = {}
    for s in SEQS:
        v = [r[key] for r in rows if r["variant"] == var and r["seq"] == s and not np.isnan(r[key])]
        if v:
            out[s] = float(np.mean(v))
    return out


def rel_ate(rows, exp, var):
    """Geometric mean over sequences of ATE(var) / ATE(paper): 1 = as good as the paper setting."""
    a, b = per_seq_mean(rows, var, "ate_all"), per_seq_mean(rows, PAPER[exp], "ate_all")
    r = [a[s] / b[s] for s in a if s in b]
    return float(np.exp(np.mean(np.log(r)))) if r else float("nan")


def overall(rows, var, key):
    m = per_seq_mean(rows, var, key)
    return float(np.mean(list(m.values()))) if m else float("nan")


def save(fig, depth, name):
    os.makedirs(FIG, exist_ok=True)
    p = os.path.join(FIG, f"{depth}_{name}.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.relpath(p, ROOT))


# ---------------------------------------------------------------- (2) query
def fig_query(depth):
    rows = load_runs(depth, "query")
    if not rows:
        return
    T = [("T B=1", "1"), ("T B=5", "5"), ("T B=20", "20"), ("T B=100", "100"), ("T B=1000", "1000")]
    S = [("S 16cm", "16cm"), ("S 32cm", "32cm"), ("S 64cm", "64cm")]
    S_MARK = ["v", "s", "D"]
    TS = [("T+S B=5 32cm", "T+S B=5"), (PAPER["query"], "T+S B=100 (논문)")]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, key, ylab in [(axs[0], "ate", "상대 ATE (논문 설정 = 1, 기하평균)"),
                          (axs[1], "ms_match", "매칭 시간 (ms/프레임, 병렬 부하 하)"),
                          (axs[2], "old100", "inlier 중 100프레임 이상 된 지도점 비율 (%)")]:
        def val(v):
            if key == "ate":
                return rel_ate(rows, "query", v)
            x = overall(rows, v, key)
            return 100 * x if key == "old100" else x
        xs = [overall(rows, v, "n_cand") for v, _ in T]
        ys = [val(v) for v, _ in T]
        ax.plot(xs, ys, linestyle="-", color="black", linewidth=1, zorder=1)
        for (v, lab), x, y in zip(T, xs, ys):
            mk(ax, x, y, COLORS[0], "o", 8, zorder=2)
            ax.annotate(f"B={lab}", (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
        xs = [overall(rows, v, "n_cand") for v, _ in S]
        ys = [val(v) for v, _ in S]
        ax.plot(xs, ys, linestyle="--", color="black", linewidth=1, zorder=1)
        for (v, lab), x, y, m in zip(S, xs, ys, S_MARK):
            mk(ax, x, y, COLORS[1], m, 8, zorder=2)
        for (v, lab), col, m in zip(TS, [COLORS[2], PAPER_COLOR], ["^", "*"]):
            mk(ax, overall(rows, v, "n_cand"), val(v), col, m, 14 if "논문" in lab else 9, zorder=3)
        ax.set_xscale("log")
        ax.set_xlabel("프레임당 쿼리 후보 지도점 수 (log)")
        ax.set_ylabel(ylab)
    L2 = lambda **k: plt.Line2D([], [], **k)  # noqa: E731
    h = [L2(color="black", ls="-", marker="o", mfc=COLORS[0], mec=COLORS[0], label="시간 쿼리 Q_T만 (버퍼 B)")]
    h += [L2(color="black", ls="--", marker=m, mfc=COLORS[1], mec=COLORS[1], label=f"공간 쿼리 Q_S만, 셀 {lab}")
          for (_, lab), m in zip(S, S_MARK)]
    h += [L2(ls="none", marker="^", mfc=COLORS[2], mec=COLORS[2], label="Q_T ∪ Q_S, B=5, 셀 32cm"),
          L2(ls="none", marker="*", ms=13, mfc=PAPER_COLOR, mec=PAPER_COLOR, label="Q_T ∪ Q_S, B=100, 셀 32cm (논문)")]
    fig.legend(handles=h, fontsize=8, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(f"시공간 쿼리: 후보 수 대비 정확도·비용·옛 지도 재사용 ({depth} depth)")
    save(fig, depth, "query_tradeoff")

    # timeline of |Q_T|, |Q_S|, overlap on the paper setting
    for seq in ["fr1_room", "fr1_teddy"]:
        L = [x for x in frames(depth, "query", PAPER["query"], seq) if "n_qt" in x]
        if not L:
            continue
        i = np.array([x["idx"] for x in L])
        sm = lambda a: np.convolve(a, np.ones(15) / 15, mode="same")  # noqa: E731
        qt, qs, qb = (np.array([x[k] for x in L], float) for k in ("n_qt", "n_qs", "n_qboth"))
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
        a1.plot(i, sm(qt), "-", color="black", lw=1.2, label="|Q_T| (최근 B=100 프레임의 참조 KF 점)")
        a1.plot(i, sm(qs), "--", color="black", lw=1.2, label="|Q_S| (보이는 32cm 셀의 점)")
        a1.plot(i, sm(qs - qb), ":", color="black", lw=1.5, label="|Q_S \\ Q_T| (공간 쿼리만 가져온 점)")
        a1.set_ylabel("지도점 수 (15프레임 이동평균)")
        a1.legend(fontsize=8)
        o = np.array([x.get("old100", np.nan) for x in L], float)
        a2.plot(i, 100 * sm(np.nan_to_num(o)), "-", color="black", lw=1.2)
        a2.set_ylabel("inlier 중 100프레임 이상\n된 지도점 (%)")
        a2.set_xlabel("프레임")
        fig.suptitle(f"{seq}: 프레임별 쿼리 구성 (논문 설정, {depth} depth, seed 0)")
        save(fig, depth, f"query_timeline_{seq}")


# ---------------------------------------------------------------- (3) keyframe rules
REASON_KO = {"few_inliers": "① inlier < 100", "low_spread": "② 분포 < 0.35", "covis_change": "③ covis KL ≥ 1"}


def fig_kfrules(depth):
    rows = load_runs(depth, "kfrules")
    if not rows:
        return
    vars_ = ["1", "1+2", "1+3", "2+3", PAPER["kfrules"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3))
    for k, v in enumerate(vars_):
        x, y = overall(rows, v, "kf_per_100f"), rel_ate(rows, "kfrules", v)
        p = v == PAPER["kfrules"]
        mk(a1, x, y, PAPER_COLOR if p else COLORS[k], "*" if p else "o", 13 if p else 9, label=f"규칙 {v}".replace("(paper)", "(논문)"))
    a1.set_xlabel("키프레임 / 100프레임 (= depth 추정 횟수)")
    a1.set_ylabel("상대 ATE (논문 설정 = 1)")
    a1.legend(fontsize=8)
    # which rule fired, counted over all sequences and seeds
    reasons = list(REASON_KO)
    cnt = {v: Counter() for v in vars_}
    for v in vars_:
        for s in SEQS:
            for sd in (0, 1, 2):
                cnt[v].update(x.get("reason") for x in frames(depth, "kfrules", v, s, sd) if x.get("kf"))
    bottom = np.zeros(len(vars_))
    for r, h in zip(reasons, HATCHES):
        h_ = np.array([cnt[v][r] / 15 for v in vars_])
        a2.bar(range(len(vars_)), h_, bottom=bottom, color="white", edgecolor="black", hatch=h, label=REASON_KO[r])
        bottom += h_
    a2.set_xticks(range(len(vars_)))
    a2.set_xticklabels([v.replace(" (paper)", "\n(논문)") for v in vars_])
    a2.set_ylabel("키프레임 수 (실행당 평균, 발동 규칙별)")
    a2.set_ylim(0, bottom.max() * 1.3)
    a2.legend(fontsize=8, loc="upper left", ncol=3)
    fig.suptitle(f"키프레임 규칙 조합 ({depth} depth)")
    save(fig, depth, "kfrules")

    # where each rule fires along a trajectory
    seq = "fr1_room"
    L = frames(depth, "kfrules", PAPER["kfrules"], seq)
    tp = os.path.join(ABL, depth, "kfrules", vdir(PAPER["kfrules"]), f"{seq}_s0", "traj_all.txt")
    if not L or not os.path.exists(tp):
        return
    P = np.loadtxt(tp)[:, 1:4]
    ax_ = np.argsort(P.std(0))[::-1][:2]
    n = min(len(P), len(L))
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(P[:n, ax_[0]], P[:n, ax_[1]], "-", color="black", lw=0.8, label="추정 궤적")
    for (r, lab), c, m in zip(REASON_KO.items(), [COLORS[0], COLORS[1], COLORS[2]], ["o", "s", "^"]):
        k = [j for j in range(n) if L[j].get("kf") and L[j].get("reason") == r]
        mk(ax, P[k, ax_[0]], P[k, ax_[1]], c, m, 6, label=lab)
    ax.set_aspect("equal")
    ax.set_xlabel("m")
    ax.set_ylabel("m")
    ax.legend(fontsize=8)
    ax.set_title(f"{seq}: 키프레임을 만든 규칙의 위치 ({depth} depth, seed 0)")
    save(fig, depth, f"kfrules_map_{seq}")


# ---------------------------------------------------------------- (1) depth only at keyframes
def fig_kfdepth(depths):
    data = {d: load_runs(d, "kfdepth") for d in depths}
    data = {d: r for d, r in data.items() if r}
    if not data:
        return
    vars_ = [PAPER["kfdepth"], "every frame"]
    labels = ["키프레임에서만\n(논문)", "매 프레임"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    w = 0.38
    for k, (d, rows) in enumerate(data.items()):
        x = np.arange(2) + (k - (len(data) - 1) / 2) * w
        a1.bar(x, [overall(rows, v, "kf_per_100f") for v in vars_], w, color="white", edgecolor="black",
               hatch=HATCHES[k], label=f"{d} depth")
        A = [per_seq_mean(rows, v, "ate_all") for v in vars_]
        for q, sq in enumerate(SEQS):
            if sq in A[0] and sq in A[1]:
                a2.plot(x, [A[0][sq], A[1][sq]], linestyle=LINESTYLES[k], color="black", lw=0.8)
                mk(a2, x, [A[0][sq], A[1][sq]], COLORS[q], "os"[k], 7,
                   label=f"{sq}" if k == 0 else None)
    for a in (a1, a2):
        a.set_xticks(range(2))
        a.set_xticklabels(labels)
    a1.set_ylabel("depth 추정 횟수 / 100프레임")
    a2.set_ylabel("ATE (m, seed 평균)")
    a2.set_title("● 실선 = GT depth,  ■ 파선 = MASt3R depth", fontsize=9)
    logy(a2)
    a1.legend(fontsize=8)
    a2.legend(fontsize=8)
    fig.suptitle("학습 depth를 키프레임에서만 쓰기 vs 매 프레임")
    save(fig, "all", "kfdepth")


# ---------------------------------------------------------------- (1b) scale alignment
def fig_scale(depths):
    """s = median(map depth / new depth) at every keyframe. With GT depth the new depth is
    metric, so s directly reads how far the map's scale has drifted from metric."""
    ds = [d for d in depths if frames(d, "scale", PAPER["scale"], "fr1_room")]
    if ds:
        fig, axs = plt.subplots(1, len(ds), figsize=(6 * len(ds), 4.2), squeeze=False)
        for k, (ax, d) in enumerate(zip(axs[0], ds)):
            for j, seq in enumerate(["fr1_room", "fr1_teddy"]):
                L = [x for x in frames(d, "scale", PAPER["scale"], seq) if x.get("kf") and "scale_raw" in x]
                mk(ax, [x["idx"] for x in L], [x["scale_raw"] for x in L], COLORS[j], "os"[j], 4, label=seq)
            ax.axhline(1, color="black", lw=0.8)
            ax.set_xlabel("프레임")
            ax.set_ylabel("키프레임 스케일 맞춤값 s")
            ax.set_title(f"{d} depth")
            ax.legend(fontsize=8)
        fig.suptitle("키프레임마다의 스케일 정렬값 s = median(지도 깊이 / 새 depth) (논문 = median, seed 0)")
        save(fig, "all", "scale_walk")

    for d in depths:
        rows = load_runs(d, "scale")
        if not rows:
            continue
        vars_ = [PAPER["scale"], "none (s=1)", "damp 0.5", "clamp 1.25"]
        fig, ax = plt.subplots(figsize=(7, 4))
        for k, s in enumerate(SEQS):
            y = [per_seq_mean(rows, v, "ate_all").get(s, np.nan) for v in vars_]
            ax.plot(range(4), y, linestyle=LINESTYLES[k], color="black", lw=1)
            mk(ax, range(4), y, COLORS[k], "o", 7, label=s)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["median\n(논문)", "정렬 안 함\n(s=1)", "감쇠 0.5", "clamp 1.25"])
        logy(ax)
        ax.set_ylabel("ATE (m, seed 평균)")
        ax.legend(fontsize=8)
        ax.set_title(f"스케일 정렬 방식별 ATE ({d} depth)")
        save(fig, d, "scale_ate")


# ---------------------------------------------------------------- uncalibrated focal
F0 = {"uncal f0=400": 400, "uncalibrated": 640, "uncal f0=525 (true)": 525, "uncal f0=800": 800}


def fig_focal(depth):
    rows = load_runs(depth, "focal")
    got = {(v, s, sd): [x["focal"] for x in frames(depth, "focal", v, s, sd) if "focal" in x]
           for v in F0 for s in SEQS for sd in (0, 1, 2)}
    got = {k: f for k, f in got.items() if f}
    if not got:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    lim = [350, 900]
    a1.plot(lim, lim, "-", color="black", lw=0.8)
    a1.axhline(FX_TRUE, color="black", lw=2, linestyle="--")
    for k, s in enumerate(SEQS):
        xs = [F0[v] * (1 + 0.01 * (k - 2)) for v in F0 for sd in (0, 1, 2) if (v, s, sd) in got]
        ys = [got[(v, s, sd)][-1] for v in F0 for sd in (0, 1, 2) if (v, s, sd) in got]
        mk(a1, xs, ys, COLORS[k], "o", 6, label=s)
    a1.annotate("추정 = 초깃값", (800, 800), textcoords="offset points", xytext=(-80, 8), fontsize=8)
    a1.annotate(f"캘리브레이션 값 {FX_TRUE:.0f}", (360, FX_TRUE), textcoords="offset points", xytext=(0, 5), fontsize=8)
    a1.set_xlabel("초기 초점거리 f₀ (px) — 첫 키프레임 역투영에 쓰임")
    a1.set_ylabel("고정된 추정 초점거리 (px)")
    a1.legend(fontsize=8)
    a1.set_title("최종 추정값은 초깃값을 따라간다 (점 = seed 하나)")
    if rows:
        vs = ["calibrated"] + list(F0)
        for k, s in enumerate(SEQS):
            y = [per_seq_mean(rows, v, "ate_all").get(s, np.nan) for v in vs]
            a2.plot(range(len(vs)), y, linestyle=LINESTYLES[k], color="black", lw=1)
            mk(a2, range(len(vs)), y, COLORS[k], "o", 7, label=s)
        a2.set_xticks(range(len(vs)))
        a2.set_xticklabels(["캘리브레이션", "f₀=400", "f₀=640\n(기본)", "f₀=525\n(정답)", "f₀=800"])
        logy(a2)
        a2.set_ylabel("ATE (m, seed 평균)")
        a2.set_title("초깃값별 정확도")
    fig.suptitle(f"캘리브레이션 없는 모드: depth+K 역투영 지도에서는 초점거리가 관측되지 않는다 ({depth} depth)")
    save(fig, depth, "focal")


# ---------------------------------------------------------------- (1c) MASt3R confidence filter
def fig_conf(depth="mast3r"):
    rows = load_runs(depth, "conf")
    if not rows:
        return
    vs = ["conf>=1.0", "conf>=1.5", "conf>=3", "conf>=6"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, key, lab in [(axs[0], "ate_all", "ATE (m, 추적된 프레임만)"), (axs[1], "lost_pct", "lost 프레임 (%)"),
                         (axs[2], "points", "지도점 수")]:
        for k, s in enumerate(SEQS):
            y = [per_seq_mean(rows, v, key).get(s, np.nan) for v in vs]
            ax.plot(range(4), y, linestyle=LINESTYLES[k], color="black", lw=1)
            mk(ax, range(4), y, COLORS[k], "o", 7, label=s)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["≥1.0", "≥1.5\n(기본)", "≥3", "≥6"])
        ax.set_xlabel("MASt3R confidence 임계값")
        ax.set_ylabel(lab)
        if key != "lost_pct":
            logy(ax)
    axs[1].legend(fontsize=8)
    fig.suptitle("MASt3R confidence 필터: 엄격할수록 남는 점은 정확하지만 적어져 추적을 잃는다 (ATE는 추적된 프레임만 계산)")
    save(fig, depth, "conf")


# ---------------------------------------------------------------- GT vs MASt3R summary
def fig_compare():
    exps = ["query", "kfrules", "kfdepth", "scale", "focal"]
    have = [e for e in exps if load_runs("gt", e) and load_runs("mast3r", e)]
    if not have:
        return
    fig, axs = plt.subplots(1, len(have), figsize=(4 * len(have), 4.5), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, e in zip(axs, have):
        vars_ = list(dict.fromkeys(r["variant"] for r in load_runs("gt", e)))
        for k, d in enumerate(["gt", "mast3r"]):
            rows = load_runs(d, e)
            y = [rel_ate(rows, e, v) for v in vars_]
            mk(ax, np.arange(len(vars_)) + (k - 0.5) * 0.25, y, COLORS[k], "os"[k], 7,
               label=f"{d} depth" if e == have[0] else None)
        ax.axhline(1, color="black", lw=0.6)
        ax.set_xticks(range(len(vars_)))
        ax.set_xticklabels([v.replace(" (paper)", "*") for v in vars_], rotation=60, ha="right", fontsize=7)
        ax.set_title(e)
        logy(ax)
    axs[0].set_ylabel("상대 ATE (각 depth의 논문 설정 = 1)")
    fig.legend(loc="upper right", fontsize=8)
    fig.suptitle("같은 front-end 변경이 GT depth와 MASt3R depth에서 주는 효과 (* = 논문 설정)")
    save(fig, "all", "gt_vs_mast3r")


def main():
    global ABL, FIG
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", nargs="+", default=["gt", "mast3r"])
    ap.add_argument("--abl", default=ABL, help="ablate.py results root (default out/abl)")
    ap.add_argument("--fig", default=FIG, help="output folder (default docs/figures)")
    a = ap.parse_args()
    ABL, FIG = os.path.abspath(a.abl), os.path.abspath(a.fig)
    for d in a.depth:
        fig_query(d)
        fig_kfrules(d)
        fig_focal(d)
    fig_kfdepth(a.depth)
    fig_scale(a.depth)
    if "mast3r" in a.depth:
        fig_conf()
    fig_compare()


if __name__ == "__main__":
    main()
