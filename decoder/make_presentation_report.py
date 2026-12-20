"""Generate clean, slide-ready figures and a concise HTML presentation report from a stage matrix scores.csv."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ALL_STAGES = ("esm_raw", "phase0", "phase1", "phase1_lora")
STAGE_LABELS = {
    "esm_raw": "ESM-2 raw",
    "phase0": "Phase 0",
    "phase1": "Phase 1",
    "phase1_lora": "Phase 1 LoRA",
}
STAGE_COLORS = {
    "esm_raw": "#64748b",
    "phase0": "#2563eb",
    "phase1": "#059669",
    "phase1_lora": "#d97706",
}
ARMS = (
    "multiclass_joint",
    "parallel_joint",
    "multiclass_joint_pair_mean",
    "parallel_joint_pair_mean",
    "multiclass_joint_esim",
    "parallel_joint_esim",
)
ARM_SHORT = {
    "multiclass_joint": "Multiclass\nMean",
    "parallel_joint": "Parallel\nMean",
    "multiclass_joint_pair_mean": "Multiclass\nPair-Mean",
    "parallel_joint_pair_mean": "Parallel\nPair-Mean",
    "multiclass_joint_esim": "Multiclass\nESIM",
    "parallel_joint_esim": "Parallel\nESIM",
}
ARM_INLINE = {
    "multiclass_joint": "Multiclass · Mean",
    "parallel_joint": "Parallel · Mean",
    "multiclass_joint_pair_mean": "Multiclass · Pair-Mean",
    "parallel_joint_pair_mean": "Parallel · Pair-Mean",
    "multiclass_joint_esim": "Multiclass · ESIM",
    "parallel_joint_esim": "Parallel · ESIM",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _active_stages(df: pd.DataFrame) -> list[str]:
    present = set(df["encoder"].unique())
    return [s for s in ALL_STAGES if s in present]


def _active_families(df: pd.DataFrame) -> list[str]:
    present = set(df["family"].unique())
    return [f for f in ("easy", "hard") if f in present]


def _pivot(df: pd.DataFrame, family: str, column: str, stages: list[str]) -> pd.DataFrame:
    sub = df[df["family"].eq(family)]
    return (
        sub.pivot_table(index="encoder", columns="decoder", values=column, aggfunc="mean")
        .reindex(index=stages, columns=ARMS)
    )


def make_fig1_macro_f1_heatmaps(df: pd.DataFrame, out_dir: Path, stages: list[str], families: list[str]) -> Path:
    fig, axes = plt.subplots(1, len(families), figsize=(8.1 * len(families), max(4.2, 0.95 * len(stages) + 1.4)),
                             layout="constrained", squeeze=False)
    for ax, fam in zip(axes[0], families):
        n_test = int(df[df["family"].eq(fam)]["test_n"].iloc[0])
        mat = _pivot(df, fam, "test_macro_f1", stages)
        vals = mat.to_numpy(dtype=float)
        vmin = max(0.0, float(np.nanmin(vals)) - 0.015)
        vmax = min(1.0, float(np.nanmax(vals)) + 0.015)
        im = ax.imshow(vals, cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")
        cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
        cbar.ax.tick_params(labelsize=9)
        ax.set_xticks(range(len(ARMS)), [ARM_SHORT[a] for a in ARMS], fontsize=9.5)
        ax.set_yticks(range(len(stages)), [STAGE_LABELS[s] for s in stages], fontsize=10.5, fontweight="bold")
        ax.set_title(f"{fam.upper()} · Test Macro-F1 (n = {n_test:,})", fontsize=12.5, fontweight="bold", pad=10, color="#0f172a")
        best_val = np.nanmax(vals)
        mid = vmin + 0.58 * (vmax - vmin)
        for (i, j), v in np.ndenumerate(vals):
            if not np.isfinite(v):
                continue
            is_best = np.isclose(v, best_val, atol=1e-9)
            row_best = np.isclose(v, np.nanmax(vals[i]), atol=1e-9)
            color = "white" if v >= mid else "#0f172a"
            ax.text(j, i, f"{v:.4f}", ha="center", va="center",
                    color=color, fontsize=10.5 if is_best else 9.8,
                    fontweight="bold" if (is_best or row_best) else "normal")
            if is_best:
                rect = patches.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96,
                                         fill=False, edgecolor="#f59e0b", linewidth=2.8)
                ax.add_patch(rect)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle(f"ContVAR MF — Local-Context Joint Decoders × {len(stages)} Encoder Stages",
                 fontsize=14, fontweight="bold", color="#0f172a")
    path = out_dir / "fig1_macro_f1_heatmaps.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def make_fig2_delta_vs_baseline(df: pd.DataFrame, out_dir: Path, stages: list[str], families: list[str]) -> Path | None:
    if "esm_raw" not in stages or len(stages) < 2:
        return None
    compare_stages = [s for s in stages if s != "esm_raw"]
    fig, axes = plt.subplots(1, len(families), figsize=(8.1 * len(families), 5.4), layout="constrained", squeeze=False)
    x = np.arange(len(ARMS))
    width = 0.72 / len(compare_stages)

    for ax, fam in zip(axes[0], families):
        mat = _pivot(df, fam, "test_macro_f1", stages)
        base = mat.loc["esm_raw"]
        max_abs = 0.015
        for idx, stage in enumerate(compare_stages):
            delta = (mat.loc[stage] - base).to_numpy(dtype=float)
            max_abs = max(max_abs, float(np.nanmax(np.abs(delta))))
            offset = (idx - (len(compare_stages) - 1) / 2) * width
            bars = ax.bar(x + offset, delta, width=width * 0.92, label=STAGE_LABELS[stage],
                          color=STAGE_COLORS[stage], edgecolor="white", linewidth=0.6)
            for bar, d in zip(bars, delta):
                va = "bottom" if d >= 0 else "top"
                pad = 0.0012 if d >= 0 else -0.0012
                ax.text(bar.get_x() + bar.get_width() / 2, d + pad, f"{d:+.3f}",
                        ha="center", va=va, fontsize=7.8, color="#1e293b", rotation=90)
        ax.axhline(0.0, color="#0f172a", linewidth=1.1)
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
        ax.set_axisbelow(True)
        lim = max_abs * 1.55
        ax.set_ylim(-lim, lim)
        ax.set_xticks(x, [ARM_SHORT[a] for a in ARMS], fontsize=9.2)
        ax.set_ylabel("Δ Macro-F1 (Stage − ESM-2 raw)", fontsize=10, color="#334155")
        ax.set_title(f"{fam.upper()} · Δ Test Macro-F1 vs. ESM-2 raw", fontsize=12.5, fontweight="bold", pad=22, color="#0f172a")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, ncol=len(compare_stages), loc="lower center", bbox_to_anchor=(0.5, 1.00), fontsize=9.5)

    fig.suptitle("Baseline (ESM-2 raw) Karşılaştırması — Fine-Tuning Kazanımı / Kaybı",
                 fontsize=14, fontweight="bold", color="#0f172a")
    path = out_dir / "fig2_delta_vs_esm_raw.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def make_fig3_gof_heatmaps(df: pd.DataFrame, out_dir: Path, stages: list[str], families: list[str]) -> Path:
    fig, axes = plt.subplots(1, len(families), figsize=(8.1 * len(families), max(4.2, 0.95 * len(stages) + 1.4)),
                             layout="constrained", squeeze=False)
    for ax, fam in zip(axes[0], families):
        f1_mat = _pivot(df, fam, "test_gof_f1", stages).to_numpy(dtype=float)
        rec_mat = _pivot(df, fam, "test_gof_recall", stages).to_numpy(dtype=float)
        vmin = max(0.0, float(np.nanmin(f1_mat)) - 0.015)
        vmax = min(1.0, float(np.nanmax(f1_mat)) + 0.015)
        im = ax.imshow(f1_mat, cmap="PuBuGn", vmin=vmin, vmax=vmax, aspect="auto")
        cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
        cbar.ax.tick_params(labelsize=9)
        ax.set_xticks(range(len(ARMS)), [ARM_SHORT[a] for a in ARMS], fontsize=9.5)
        ax.set_yticks(range(len(stages)), [STAGE_LABELS[s] for s in stages], fontsize=10.5, fontweight="bold")
        ax.set_title(f"{fam.upper()} · Test GOF F1 (alt satır: GOF Recall)", fontsize=12.2, fontweight="bold", pad=10, color="#0f172a")
        best_val = np.nanmax(f1_mat)
        mid = vmin + 0.58 * (vmax - vmin)
        for (i, j), v in np.ndenumerate(f1_mat):
            if not np.isfinite(v):
                continue
            r = rec_mat[i, j]
            is_best = np.isclose(v, best_val, atol=1e-9)
            color = "white" if v >= mid else "#0f172a"
            ax.text(j, i - 0.10, f"{v:.3f}", ha="center", va="center",
                    color=color, fontsize=10.5 if is_best else 9.8,
                    fontweight="bold" if is_best else "normal")
            ax.text(j, i + 0.23, f"R={r:.3f}", ha="center", va="center",
                    color=color, fontsize=8.0, alpha=0.9)
            if is_best:
                rect = patches.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96,
                                         fill=False, edgecolor="#f59e0b", linewidth=2.8)
                ax.add_patch(rect)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Azınlık Sınıf Performansı — Test GOF F1 & GOF Recall",
                 fontsize=14, fontweight="bold", color="#0f172a")
    path = out_dir / "fig3_gof_f1_heatmaps.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def make_fig4_architecture_summary(df: pd.DataFrame, out_dir: Path, stages: list[str], families: list[str]) -> Path:
    fig, axes = plt.subplots(2, len(families), figsize=(7.8 * len(families), 8.6), layout="constrained", squeeze=False)

    for col, fam in enumerate(families):
        sub = df[df["family"].eq(fam)]
        lo = max(0.0, float(sub["test_macro_f1"].min()) - 0.025)
        hi = min(1.0, float(sub["test_macro_f1"].max()) + 0.020)

        ax = axes[0, col]
        means = [sub[sub["encoder"].eq(s)]["test_macro_f1"].mean() for s in stages]
        maxes = [sub[sub["encoder"].eq(s)]["test_macro_f1"].max() for s in stages]
        x = np.arange(len(stages))
        ax.bar(x, means, width=0.52, color=[STAGE_COLORS[s] for s in stages], alpha=0.82, label="6-Decoder Ort.")
        ax.scatter(x, maxes, color="#0f172a", s=65, zorder=5, marker="D", label="En İyi Decoder")
        span = hi - lo
        for i, (m, mx) in enumerate(zip(means, maxes)):
            ax.text(i, m - 0.04 * span, f"ort {m:.4f}", ha="center", va="top", color="white", fontsize=8.8, fontweight="bold")
            ax.text(i, mx + 0.025 * span, f"max {mx:.4f}", ha="center", va="bottom", color="#0f172a", fontsize=9.0, fontweight="bold")
        ax.set_xticks(x, [STAGE_LABELS[s] for s in stages], fontsize=10, fontweight="bold")
        ax.set_ylim(lo, hi)
        ax.set_ylabel("Test Macro-F1", fontsize=10)
        ax.set_title(f"{fam.upper()} · Encoder Özeti (6 Decoder Ort. & En İyi)", fontsize=11.8, fontweight="bold", pad=22, color="#0f172a")
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.00), fontsize=9)

        ax = axes[1, col]
        x = np.arange(len(ARMS))
        means = [sub[sub["decoder"].eq(a)]["test_macro_f1"].mean() for a in ARMS]
        ax.bar(x, means, width=0.56, color="#e2e8f0", edgecolor="#94a3b8", linewidth=1.0, zorder=1)
        for i, m in enumerate(means):
            ax.text(i, lo + 0.03 * span, f"ort {m:.4f}", ha="center", va="bottom",
                    fontsize=8.3, color="#334155", fontweight="bold")
        offsets = np.linspace(-0.15, 0.15, len(stages)) if len(stages) > 1 else [0.0]
        for si, stage in enumerate(stages):
            vals = [sub[(sub["decoder"].eq(a)) & (sub["encoder"].eq(stage))]["test_macro_f1"].mean() for a in ARMS]
            ax.scatter(x + offsets[si], vals, color=STAGE_COLORS[stage], s=55, zorder=4,
                       edgecolor="white", linewidth=0.7, label=STAGE_LABELS[stage])
        ax.set_xticks(x, [ARM_SHORT[a] for a in ARMS], fontsize=9.2)
        ax.set_ylim(lo, hi)
        ax.set_ylabel("Test Macro-F1", fontsize=10)
        ax.set_title(f"{fam.upper()} · Decoder Özeti ({len(stages)} Encoder Ort. & Noktalar)", fontsize=11.8, fontweight="bold", color="#0f172a")
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, ncol=len(stages), loc="upper center", fontsize=8.8)

    fig.suptitle("Encoder ve Decoder Mimarisi Özet Karşılaştırması",
                 fontsize=14, fontweight="bold", color="#0f172a")
    path = out_dir / "fig4_architecture_summary.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _html_table(df: pd.DataFrame, family: str) -> str:
    sub = df[df["family"].eq(family)].copy()
    sub = sub.sort_values("test_macro_f1", ascending=False)
    best_f1 = sub["test_macro_f1"].max()
    best_gof = sub["test_gof_f1"].max()
    rows = []
    for rank, (_, r) in enumerate(sub.iterrows(), 1):
        hl = " class='top-row'" if rank <= 3 else ""
        f1_s = f"<b>{r.test_macro_f1:.4f}</b>" if np.isclose(r.test_macro_f1, best_f1) else f"{r.test_macro_f1:.4f}"
        gof_s = f"<b>{r.test_gof_f1:.4f}</b>" if np.isclose(r.test_gof_f1, best_gof) else f"{r.test_gof_f1:.4f}"
        stage_badge = f"<span class='badge b-{r.encoder}'>{STAGE_LABELS[r.encoder]}</span>"
        rows.append(
            f"<tr{hl}><td>{rank}</td><td>{stage_badge}</td><td>{ARM_INLINE[r.decoder]}</td>"
            f"<td>{f1_s}</td><td>{r.val_macro_f1:.4f}</td><td>{r.test_accuracy:.4f}</td>"
            f"<td>{r.test_lof_f1:.4f}</td><td>{gof_s}</td><td>{r.test_neutral_f1:.4f}</td>"
            f"<td>{r.test_gof_recall:.4f}</td><td>{int(r.best_epoch)}</td></tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>#</th><th>Encoder</th><th>Decoder</th><th>Test F1</th><th>Val F1</th><th>Acc</th>"
        "<th>LOF F1</th><th>GOF F1</th><th>NEU F1</th><th>GOF Rec</th><th>Epoch</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def build_html(df: pd.DataFrame, out_dir: Path, stages: list[str], families: list[str], has_fig2: bool) -> Path:
    kpi_cards = []
    for fam in families:
        sub = df[df["family"].eq(fam)]
        best = sub.loc[sub["test_macro_f1"].idxmax()]
        best_gof = sub.loc[sub["test_gof_f1"].idxmax()]
        kpi_cards.append(
            f"<div class='kpi'><div class='lbl'>En İyi {fam.upper()} Macro-F1</div>"
            f"<div class='val'>{best.test_macro_f1:.4f}</div>"
            f"<div class='meta'>{STAGE_LABELS[best.encoder]} · {ARM_INLINE[best.decoder]}</div></div>"
        )
        kpi_cards.append(
            f"<div class='kpi'><div class='lbl'>En İyi {fam.upper()} GOF F1</div>"
            f"<div class='val'>{best_gof.test_gof_f1:.4f}</div>"
            f"<div class='meta'>{STAGE_LABELS[best_gof.encoder]} · {ARM_INLINE[best_gof.decoder]} (R={best_gof.test_gof_recall:.3f})</div></div>"
        )

    stage_list = " · ".join(STAGE_LABELS[s] for s in stages)
    fam_pills = "".join(
        f"<span class='pill'>{fam.upper()} Test: n = {int(df[df['family'].eq(fam)]['test_n'].iloc[0]):,}</span>"
        for fam in families
    )
    slide_no = 1
    slides = [
        f"<section class='slide'><h2>{slide_no}. Test Macro-F1 Matrisi</h2>"
        f"<img class='fig' src='fig1_macro_f1_heatmaps.png' alt='Test Macro-F1 Heatmaps'></section>"
    ]
    if has_fig2:
        slide_no += 1
        slides.append(
            f"<section class='slide'><h2>{slide_no}. Baseline (ESM-2 raw) Farkı — Δ Test Macro-F1</h2>"
            f"<img class='fig' src='fig2_delta_vs_esm_raw.png' alt='Delta vs ESM-2 raw'></section>"
        )
    slide_no += 1
    slides.append(
        f"<section class='slide'><h2>{slide_no}. Azınlık Sınıfı: Test GOF F1 &amp; GOF Recall</h2>"
        f"<img class='fig' src='fig3_gof_f1_heatmaps.png' alt='GOF F1 and Recall'></section>"
    )
    slide_no += 1
    slides.append(
        f"<section class='slide'><h2>{slide_no}. Encoder &amp; Decoder Mimarisi Özeti</h2>"
        f"<img class='fig' src='fig4_architecture_summary.png' alt='Architecture Summary'></section>"
    )
    for fam in reversed(families):  # HARD first when both are present
        slide_no += 1
        n_test = int(df[df["family"].eq(fam)]["test_n"].iloc[0])
        slides.append(
            f"<section class='slide'><h2>{slide_no}. Tam Sonuç Tablosu — {fam.upper()} (Test Macro-F1 Sıralı, n = {n_test:,})</h2>"
            f"{_html_table(df, fam)}</section>"
        )

    html = f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>ContVAR MF · {len(stages)} Encoder × 6 Local-Context Joint Decoder Sonuç Raporu</title>
<style>
  :root {{ --bg: #f8fafc; --card: #ffffff; --ink: #0f172a; --muted: #475569; --line: #e2e8f0; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 28px; background: var(--bg); color: var(--ink);
          font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  .deck {{ max-width: 1220px; margin: 0 auto; display: flex; flex-direction: column; gap: 22px; }}
  .slide {{ background: var(--card); border: 1px solid var(--line); border-radius: 14px;
            padding: 24px 28px; box-shadow: 0 2px 10px rgba(15,23,42,.04); page-break-after: always; }}
  .slide:last-child {{ page-break-after: auto; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; }}
  h2 {{ margin: 0 0 14px; font-size: 18px; }}
  .sub {{ color: var(--muted); font-size: 13px; margin: 0 0 18px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-top: 12px; }}
  .kpi {{ border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; background: #fcfdff; }}
  .kpi .lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); font-weight: 700; }}
  .kpi .val {{ font-size: 26px; font-weight: 800; margin: 4px 0; color: #0f172a; }}
  .kpi .meta {{ font-size: 12px; color: #334155; }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }}
  .pill {{ background: #eef2ff; color: #1e3a8a; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  img.fig {{ width: 100%; height: auto; border-radius: 8px; border: 1px solid #eef2f7; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 7px 9px; border-bottom: 1px solid var(--line); text-align: right; }}
  th:nth-child(1), td:nth-child(1), th:nth-child(2), td:nth-child(2), th:nth-child(3), td:nth-child(3) {{ text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 700; color: #1e293b; }}
  tr.top-row td {{ background: #f0fdf4; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 6px; font-weight: 700; font-size: 11.5px; color: white; }}
  .b-esm_raw {{ background: #64748b; }}
  .b-phase0 {{ background: #2563eb; }}
  .b-phase1 {{ background: #059669; }}
  .b-phase1_lora {{ background: #d97706; }}
  @media print {{ body {{ background: white; padding: 0; }} .slide {{ box-shadow: none; border: none; padding: 12px 0; }} }}
</style>
</head>
<body>
<div class="deck">
  <section class="slide">
    <h1>ContVAR · Molecular Function · {len(stages)} Encoder × 6 Local-Context Joint Decoder</h1>
    <p class="sub">First1022 · Window-7 Local Context (Mean / Pair-Mean / ESIM) · Multiclass &amp; Parallel · Joint · Toplam {len(df)} Fit</p>
    <div class="pills">
      <span class="pill">Encoderlar: {stage_list}</span>
      <span class="pill">Decoderlar: Multiclass/Parallel × Mean/Pair-Mean/ESIM (Joint)</span>
      {fam_pills}
    </div>
    <div class="kpis">{''.join(kpi_cards)}</div>
  </section>
  {''.join(slides)}
</div>
</body>
</html>
"""
    path = out_dir / "index.html"
    path.write_text(html, encoding="utf-8")
    return path


def generate_report(matrix_dir: Path) -> Path:
    matrix_dir = Path(matrix_dir).expanduser().resolve()
    df = pd.read_csv(matrix_dir / "scores.csv")
    stages = _active_stages(df)
    families = _active_families(df)
    out_dir = matrix_dir / "presentation_report"
    out_dir.mkdir(parents=True, exist_ok=True)
    make_fig1_macro_f1_heatmaps(df, out_dir, stages, families)
    fig2 = make_fig2_delta_vs_baseline(df, out_dir, stages, families)
    make_fig3_gof_heatmaps(df, out_dir, stages, families)
    make_fig4_architecture_summary(df, out_dir, stages, families)
    index = build_html(df, out_dir, stages, families, has_fig2=fig2 is not None)
    print(f"[REPORT READY] {index}", flush=True)
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix_dir", type=Path, help="Completed stage matrix directory containing scores.csv")
    args = parser.parse_args()
    generate_report(args.matrix_dir)


if __name__ == "__main__":
    main()
