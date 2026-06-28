"""
Estudo Experimental Robusto – Empacotamento Bidimensional 2D
Trabalho Prático – Otimização de Sistemas – PUC Minas

Design experimental:
  - 6 tamanhos de instância: n = 10, 20, 30, 40, 50, 75
  - 2 distribuições: uniforme e mista
  - 10 sementes por configuração  →  12 × 10 = 120 execuções por algoritmo
  - Métricas: aproveitamento médio ± DP, tempo médio, itens alocados médio
  - MIP executado apenas em n=10 para estabelecer referência ótima

Autor: Daniel Valadares de Souza Felix
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import time
import statistics
import pathlib
import random
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec

from bin_packing import (
    Item, Placement,
    solve_blf, solve_skyline, solve_mip,
    generate_uniform, generate_mixed,
    _draw_bin,
)

# ─────────────────────────────────────────────────────────────
# Configuração dos experimentos
# ─────────────────────────────────────────────────────────────

N_SIZES     = [10, 20, 30, 40, 50, 75]
N_SEEDS     = 10                   # execuções por configuração
SEEDS       = list(range(42, 42 + N_SEEDS))
W, H        = 100.0, 100.0
MIP_N_LIMIT = 10                   # MIP só para n ≤ este valor
MIP_TLIMIT  = 30                   # segundos por seed (suficiente para n=10 com CBC)

OUT_DIR = pathlib.Path(__file__).parent / "resultados"
OUT_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────
# Execução de uma configuração
# ─────────────────────────────────────────────────────────────

def run_config(n: int, dist: str, gen_fn, run_mip: bool) -> dict:
    """
    Executa BLF, SBF (e opcionalmente MIP) para 'n_seeds' sementes.
    Retorna estatísticas agregadas por algoritmo.
    """
    stats = {alg: {"pct": [], "time": [], "placed": []}
             for alg in (["BLF", "SBF"] + (["MIP"] if run_mip else []))}

    for seed in SEEDS:
        items = gen_fn(n, W, H, seed=seed)

        pl, pct, t = solve_blf(items, W, H)
        stats["BLF"]["pct"].append(pct)
        stats["BLF"]["time"].append(t)
        stats["BLF"]["placed"].append(len(pl))

        pl, pct, t = solve_skyline(items, W, H)
        stats["SBF"]["pct"].append(pct)
        stats["SBF"]["time"].append(t)
        stats["SBF"]["placed"].append(len(pl))

        if run_mip:
            pl, pct, t, _ = solve_mip(items, W, H, time_limit=MIP_TLIMIT)
            stats["MIP"]["pct"].append(pct)
            stats["MIP"]["time"].append(t)
            stats["MIP"]["placed"].append(len(pl))

    def agg(vals):
        return {
            "mean": statistics.mean(vals),
            "std":  statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "min":  min(vals),
            "max":  max(vals),
        }

    return {alg: {k: agg(v) for k, v in data.items()}
            for alg, data in stats.items()}


# ─────────────────────────────────────────────────────────────
# Geração da tabela de resultados
# ─────────────────────────────────────────────────────────────

def print_table(results: list[dict]) -> None:
    hdr = (f"{'n':>4} {'Dist':8}  "
           f"{'BLF%':>9} {'±':>6}  "
           f"{'SBF%':>9} {'±':>6}  "
           f"{'ΔBLF-SBF':>9}  "
           f"{'tBLF(ms)':>10} {'tSBF(ms)':>10}  "
           f"{'MIP%':>9} {'tMIP(s)':>9}")
    print("\n" + "=" * len(hdr))
    print("RESULTADOS – média ± desvio padrão  |  10 sementes por configuração")
    print("=" * len(hdr))
    print(hdr)
    print("-" * len(hdr))

    for r in results:
        blf = r["stats"]["BLF"]
        sbf = r["stats"]["SBF"]
        delta = blf["pct"]["mean"] - sbf["pct"]["mean"]
        mip_s = r["stats"].get("MIP")
        mip_str = (f"{mip_s['pct']['mean']:9.2f} {mip_s['time']['mean']:9.2f}"
                   if mip_s else f"{'—':>9} {'—':>9}")
        print(
            f"{r['n']:>4} {r['dist']:8}  "
            f"{blf['pct']['mean']:9.2f} {blf['pct']['std']:6.2f}  "
            f"{sbf['pct']['mean']:9.2f} {sbf['pct']['std']:6.2f}  "
            f"{delta:+9.2f}  "
            f"{blf['time']['mean']*1000:10.3f} {sbf['time']['mean']*1000:10.3f}  "
            f"{mip_str}"
        )
    print("-" * len(hdr))


# ─────────────────────────────────────────────────────────────
# Gráfico 1 – Aproveitamento médio BLF vs SBF por n e distribuição
# ─────────────────────────────────────────────────────────────

def plot_utilization(results: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    for ax, dist in zip(axes, ["uniform", "mixed"]):
        rows = [r for r in results if r["dist"] == dist]
        ns   = [r["n"] for r in rows]
        blf_mean = [r["stats"]["BLF"]["pct"]["mean"] for r in rows]
        blf_std  = [r["stats"]["BLF"]["pct"]["std"]  for r in rows]
        sbf_mean = [r["stats"]["SBF"]["pct"]["mean"] for r in rows]
        sbf_std  = [r["stats"]["SBF"]["pct"]["std"]  for r in rows]

        ax.errorbar(ns, blf_mean, yerr=blf_std, marker="o", capsize=4,
                    label="Bottom-Left Fill (BLF)", color="#4C72B0", linewidth=2)
        ax.errorbar(ns, sbf_mean, yerr=sbf_std, marker="s", capsize=4,
                    label="Skyline Best-Fit (SBF)", color="#DD8452", linewidth=2)

        # Linha de referência MIP (n=10)
        mip_rows = [r for r in rows if "MIP" in r["stats"]]
        if mip_rows:
            mip_val = mip_rows[0]["stats"]["MIP"]["pct"]["mean"]
            ax.axhline(mip_val, color="green", linestyle="--", linewidth=1.2,
                       label=f"MIP ótimo (n=10) = {mip_val:.1f}%")
            ax.annotate(f"MIP ótimo\n{mip_val:.1f}%",
                        xy=(10, mip_val), xytext=(20, mip_val - 6),
                        fontsize=8, color="green",
                        arrowprops=dict(arrowstyle="->", color="green", lw=1))

        dist_label = "Uniforme" if dist == "uniform" else "Mista"
        ax.set_title(f"Distribuição {dist_label}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Número de itens (n)")
        ax.set_ylabel("Aproveitamento médio (%)")
        ax.set_xticks(ns)
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(50, 105)

    fig.suptitle("Aproveitamento de Área – BLF vs SBF (média ± desvio padrão, 10 sementes)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    path = OUT_DIR / "fig_aproveitamento.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[Figura] Aproveitamento salvo em: {path}")
    plt.close()


# ─────────────────────────────────────────────────────────────
# Gráfico 2 – Tempo de execução (escala log)
# ─────────────────────────────────────────────────────────────

def plot_time(results: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)

    for ax, dist in zip(axes, ["uniform", "mixed"]):
        rows = [r for r in results if r["dist"] == dist]
        ns   = [r["n"] for r in rows]
        blf_ms = [r["stats"]["BLF"]["time"]["mean"] * 1000 for r in rows]
        sbf_ms = [r["stats"]["SBF"]["time"]["mean"] * 1000 for r in rows]

        ax.plot(ns, blf_ms, marker="o", label="BLF", color="#4C72B0", linewidth=2)
        ax.plot(ns, sbf_ms, marker="s", label="SBF", color="#DD8452", linewidth=2)

        # MIP em escala separada (segundos → ms)
        mip_rows = [r for r in rows if "MIP" in r["stats"]]
        if mip_rows:
            mip_ms = mip_rows[0]["stats"]["MIP"]["time"]["mean"] * 1000
            ax.scatter([mip_rows[0]["n"]], [mip_ms], marker="*", s=150,
                       color="green", zorder=5,
                       label=f"MIP n=10 ({mip_ms/1000:.1f}s)")

        dist_label = "Uniforme" if dist == "uniform" else "Mista"
        ax.set_title(f"Distribuição {dist_label}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Número de itens (n)")
        ax.set_ylabel("Tempo médio (ms)")
        ax.set_xticks(ns)
        ax.set_yscale("log")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3, which="both")

    fig.suptitle("Tempo de Execução – BLF vs SBF (escala logarítmica, 10 sementes)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    path = OUT_DIR / "fig_tempo.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[Figura] Tempo salvo em: {path}")
    plt.close()


# ─────────────────────────────────────────────────────────────
# Gráfico 3 – Visualização qualitativa (melhor seed de cada dist, n=30)
# ─────────────────────────────────────────────────────────────

def plot_qualitative() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 11))

    configs = [
        ("Uniforme, n=30", generate_uniform, 30, 42),
        ("Mista, n=30",    generate_mixed,   30, 42),
    ]
    algos = [
        ("Bottom-Left Fill (BLF)", solve_blf),
        ("Skyline Best-Fit (SBF)", solve_skyline),
    ]

    for row, (dist_label, gen_fn, n, seed) in enumerate(configs):
        items = gen_fn(n, W, H, seed=seed)
        for col, (alg_label, fn) in enumerate(algos):
            pl, pct, t = fn(items, W, H)
            title = (f"{alg_label}\n"
                     f"{pct:.1f}% aproveitado  |  {t*1000:.2f}ms  |  "
                     f"{len(pl)}/{n} itens  |  {dist_label}")
            _draw_bin(pl, W, H, title, axes[row][col])

    fig.suptitle("Visualização Qualitativa das Soluções – n=30",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    path = OUT_DIR / "fig_qualitativa.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[Figura] Qualitativa salvo em: {path}")
    plt.close()


# ─────────────────────────────────────────────────────────────
# Gráfico 4 – Uma figura por cenário (BLF | SBF lado a lado)
# ─────────────────────────────────────────────────────────────

def plot_cenarios() -> None:
    """
    Gera uma figura por configuração (n × distribuição), mostrando
    BLF e SBF lado a lado usando a seed 42. Salva em
    resultados/cenario_n<N>_<dist>.png
    """
    dists = [
        ("uniform", generate_uniform, "Uniforme"),
        ("mixed",   generate_mixed,   "Mista"),
    ]
    algos = [
        ("BLF – Bottom-Left Fill", solve_blf),
        ("SBF – Skyline Best-Fit", solve_skyline),
    ]
    SEED = 42

    for n in N_SIZES:
        for dist_key, gen_fn, dist_label in dists:
            items = gen_fn(n, W, H, seed=SEED)

            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            fig.suptitle(
                f"Cenário: n={n} itens  |  Distribuição {dist_label}  |  seed={SEED}",
                fontsize=13, fontweight="bold"
            )

            for ax, (alg_label, fn) in zip(axes, algos):
                pl, pct, t = fn(items, W, H)
                title = (f"{alg_label}\n"
                         f"{pct:.1f}% aproveitado  ·  {t*1000:.2f} ms  ·  "
                         f"{len(pl)}/{n} itens alocados")
                _draw_bin(pl, W, H, title, ax)

            plt.tight_layout()
            fname = OUT_DIR / f"cenario_n{n:02d}_{dist_key}.png"
            plt.savefig(fname, dpi=150, bbox_inches="tight")
            print(f"[Figura] {fname.name}")
            plt.close()


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main():
    all_results = []
    dists = [("uniform", generate_uniform), ("mixed", generate_mixed)]

    print(f"Executando {len(N_SIZES) * len(dists) * N_SEEDS * 2} rodadas "
          f"+ MIP para n<={MIP_N_LIMIT} ...")

    for n in N_SIZES:
        for dist, gen_fn in dists:
            run_mip = (n <= MIP_N_LIMIT)
            print(f"  n={n:>3}  dist={dist}  mip={'sim' if run_mip else 'não'}", end=" ... ", flush=True)
            t0 = time.time()
            stats = run_config(n, dist, gen_fn, run_mip)
            elapsed = time.time() - t0
            all_results.append({"n": n, "dist": dist, "stats": stats})
            print(f"concluído em {elapsed:.1f}s")

    print_table(all_results)
    plot_utilization(all_results)
    plot_time(all_results)
    plot_qualitative()
    print("\nGerando figuras individuais por cenário...")
    plot_cenarios()
    print("\nConcluído. Figuras salvas em:", OUT_DIR)


if __name__ == "__main__":
    main()
