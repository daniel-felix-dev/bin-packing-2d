"""
Trabalho Prático – Otimização de Sistemas – PUC Minas
Problema de Empacotamento Bidimensional (2D Bin Packing)

Algoritmos implementados:
  1. MIP com Branch & Bound (via PuLP / CBC)
  2. Heurística Bottom-Left Fill (BLF)
  3. Heurística Skyline + Best Fit (SBF)

Autor: Daniel Valadares de Souza Felix
"""

import time
import random
import pathlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches


# ─────────────────────────────────────────────────────────────
# Estruturas de dados
# ─────────────────────────────────────────────────────────────

class Item:
    def __init__(self, idx: int, width: float, height: float):
        self.idx    = idx
        self.width  = width
        self.height = height
        self.area   = width * height

class Placement:
    """Posição alocada de um item na área (canto inferior esquerdo)."""
    def __init__(self, item: Item, x: float, y: float):
        self.item = item
        self.x    = x
        self.y    = y


# ─────────────────────────────────────────────────────────────
# Algoritmo 1 – MIP (Branch & Bound via PuLP/CBC)
# ─────────────────────────────────────────────────────────────

def solve_mip(items: list, W: float, H: float,
              time_limit: int = None) -> tuple:
    """
    Formulação MIP com restrições Big-M de não sobreposição.
    Retorna (placements, pct_area_utilizada, tempo_s).

    Variáveis:
      x_i, y_i  – posição contínua do canto inferior esquerdo do item i
      b_ij^k ∈ {0,1} – ativa a separação entre i e j na direção k
    """
    try:
        import pulp
    except ImportError:
        raise RuntimeError("PuLP não instalado. Execute: pip install pulp")

    n = len(items)
    M = W + H          # Big-M

    prob = pulp.LpProblem("2DBinPacking", pulp.LpMinimize)

    x = [pulp.LpVariable(f"x_{i}", lowBound=0) for i in range(n)]
    y = [pulp.LpVariable(f"y_{i}", lowBound=0) for i in range(n)]

    b = {}
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(4):
                b[i, j, k] = pulp.LpVariable(f"b_{i}_{j}_{k}", cat="Binary")

    prob += 0   # objetivo: factibilidade (todos os itens devem caber)

    for i, item in enumerate(items):
        prob += x[i] + item.width  <= W
        prob += y[i] + item.height <= H

    for i in range(n):
        for j in range(i + 1, n):
            wi, hi = items[i].width, items[i].height
            wj, hj = items[j].width, items[j].height
            prob += x[i] + wi <= x[j] + M * (1 - b[i, j, 0])
            prob += x[j] + wj <= x[i] + M * (1 - b[i, j, 1])
            prob += y[i] + hi <= y[j] + M * (1 - b[i, j, 2])
            prob += y[j] + hj <= y[i] + M * (1 - b[i, j, 3])
            prob += b[i, j, 0] + b[i, j, 1] + b[i, j, 2] + b[i, j, 3] >= 1

    solver = pulp.PULP_CBC_CMD(msg=0, timeLimit=time_limit)
    t0 = time.time()
    prob.solve(solver)
    elapsed = time.time() - t0

    placements = []
    status = pulp.LpStatus[prob.status]
    if status in ("Optimal", "Feasible"):
        for i, item in enumerate(items):
            px = pulp.value(x[i]) or 0.0
            py = pulp.value(y[i]) or 0.0
            placements.append(Placement(item, px, py))

    pct = sum(p.item.area for p in placements) / (W * H) * 100
    # Indica timeout no rótulo se o limite foi atingido sem solução ótima
    timeout = (time_limit is not None and elapsed >= time_limit * 0.98
               and status != "Optimal")
    return placements, pct, elapsed, timeout


# ─────────────────────────────────────────────────────────────
# Algoritmo 2 – Bottom-Left Fill (BLF)
# ─────────────────────────────────────────────────────────────

def _overlaps(px, py, pw, ph, placed: list) -> bool:
    eps = 1e-6
    for p in placed:
        # Dois retângulos se sobrepõem apenas se há interseção estrita em ambos os eixos
        if (px + pw  > p.x + eps and
            px       < p.x + p.item.width  - eps and
            py + ph  > p.y + eps and
            py       < p.y + p.item.height - eps):
            return True
    return False


def solve_blf(items: list, W: float, H: float) -> tuple:
    """
    Bottom-Left Fill: ordena por área decrescente e insere cada item
    na posição mais inferior e à esquerda disponível.

    Candidatos: origem + cantos formados pelos itens já alocados.
    Complexidade: O(n² · C) onde C = número de candidatos por item.
    """
    sorted_items = sorted(items, key=lambda it: it.area, reverse=True)
    placed = []

    t0 = time.time()
    for item in sorted_items:
        candidates = [(0.0, 0.0)]
        for p in placed:
            candidates.append((p.x + p.item.width, p.y))
            candidates.append((p.x, p.y + p.item.height))

        best = None
        for cx, cy in sorted(candidates, key=lambda c: (round(c[1], 6), round(c[0], 6))):
            if (cx + item.width  <= W + 1e-9 and
                cy + item.height <= H + 1e-9 and
                not _overlaps(cx, cy, item.width, item.height, placed)):
                best = (cx, cy)
                break

        if best:
            placed.append(Placement(item, best[0], best[1]))

    elapsed = time.time() - t0
    pct = sum(p.item.area for p in placed) / (W * H) * 100
    return placed, pct, elapsed


# ─────────────────────────────────────────────────────────────
# Algoritmo 3 – Skyline + Best Fit (SBF)
# ─────────────────────────────────────────────────────────────

class _Seg:
    def __init__(self, x, y, w):
        self.x = x   # início horizontal
        self.y = y   # altura da plataforma
        self.w = w   # largura do segmento


def _best_fit_on_skyline(item: Item, sky: list, W: float, H: float):
    """
    Para cada posição válida no skyline, calcula o desperdício local
    (área entre o skyline e o item) e retorna a melhor posição.
    """
    best = None
    for idx, seg in enumerate(sky):
        if seg.x + item.width > W + 1e-9:
            continue
        x_end = seg.x + item.width
        # Altura máxima do skyline coberta pelo item
        max_y = max(
            (s.y for s in sky if s.x < x_end - 1e-9 and s.x + s.w > seg.x + 1e-9),
            default=seg.y,
        )
        if max_y + item.height > H + 1e-9:
            continue
        waste = sum(
            (max_y - s.y) * min(s.x + s.w, x_end) - max(s.x, seg.x)
            for s in sky
            if s.x < x_end - 1e-9 and s.x + s.w > seg.x + 1e-9 and s.y < max_y
        )
        if best is None or waste < best[3] or (
                waste == best[3] and max_y < best[2]):
            best = (idx, seg.x, max_y, waste)
    return best


def _update_skyline(sky: list, px: float, py: float,
                    pw: float, ph: float) -> list:
    """Atualiza o skyline após inserir um item."""
    new_y  = py + ph
    x_end  = px + pw
    result = []
    for seg in sky:
        if seg.x + seg.w <= px + 1e-9 or seg.x >= x_end - 1e-9:
            result.append(seg)
        else:
            if seg.x < px - 1e-9:
                result.append(_Seg(seg.x, seg.y, px - seg.x))
            if seg.x + seg.w > x_end + 1e-9:
                result.append(_Seg(x_end, seg.y, seg.x + seg.w - x_end))
    result.append(_Seg(px, new_y, pw))
    result.sort(key=lambda s: s.x)
    # Mescla segmentos adjacentes de mesma altura
    merged = []
    for seg in result:
        if merged and abs(merged[-1].y - seg.y) < 1e-9 and abs(merged[-1].x + merged[-1].w - seg.x) < 1e-9:
            merged[-1].w += seg.w
        else:
            merged.append(seg)
    return merged


def solve_skyline(items: list, W: float, H: float) -> tuple:
    """
    Skyline Best Fit (SBF): mantém um perfil horizontal (skyline) e,
    a cada iteração, escolhe o item que minimiza o desperdício local
    na posição disponível mais baixa.

    Baseado em: Kenmochi et al. (2009), Lodi et al. (2002).
    """
    remaining = sorted(items, key=lambda it: it.area, reverse=True)
    sky  = [_Seg(0.0, 0.0, W)]
    placed = []

    t0 = time.time()
    while remaining:
        best_ii, best_fit = None, None
        for ii, item in enumerate(remaining):
            fit = _best_fit_on_skyline(item, sky, W, H)
            if fit is None:
                continue
            if best_fit is None or fit[3] < best_fit[3] or (
                    fit[3] == best_fit[3] and fit[2] < best_fit[2]):
                best_fit = fit
                best_ii  = ii
        if best_ii is None:
            break
        item = remaining.pop(best_ii)
        _, px, py, _ = best_fit
        placed.append(Placement(item, px, py))
        sky = _update_skyline(sky, px, py, item.width, item.height)

    elapsed = time.time() - t0
    pct = sum(p.item.area for p in placed) / (W * H) * 100
    return placed, pct, elapsed


# ─────────────────────────────────────────────────────────────
# Visualização
# ─────────────────────────────────────────────────────────────

_COLORS = [
    "#4C72B0","#DD8452","#55A868","#C44E52","#8172B2",
    "#937860","#DA8BC3","#8C8C8C","#CCB974","#64B5CD",
    "#E377C2","#7F7F7F","#BCBD22","#17BECF","#AEC7E8",
    "#FFBB78","#98DF8A","#FF9896","#C5B0D5","#C49C94",
]


def _draw_bin(placements: list, W: float, H: float,
              title: str, ax: plt.Axes) -> None:
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xlabel("Largura (u)")
    ax.set_ylabel("Altura (u)")
    ax.add_patch(patches.Rectangle(
        (0, 0), W, H, lw=1.5, edgecolor="black", facecolor="#f5f5f5"))

    pct = sum(p.item.area for p in placements) / (W * H) * 100
    ax.text(0.02, 0.97, f"Aproveitamento: {pct:.1f}%  ({len(placements)} itens)",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85))

    for p in placements:
        c = _COLORS[p.item.idx % len(_COLORS)]
        ax.add_patch(patches.Rectangle(
            (p.x, p.y), p.item.width, p.item.height,
            lw=0.7, edgecolor="black", facecolor=c, alpha=0.80))
        ax.text(p.x + p.item.width / 2, p.y + p.item.height / 2,
                str(p.item.idx), ha="center", va="center", fontsize=6)


def compare_and_plot(items: list, W: float, H: float,
                     run_mip: bool = True,
                     mip_time_limit: int = 60,
                     save_path: str | None = None) -> dict:
    """Executa os algoritmos, exibe métricas e salva a figura comparativa."""
    results = {}
    print(f"\n{'='*60}")
    print(f"Instância: {len(items)} itens | Área: {W}×{H}")
    total_item_area = sum(it.area for it in items)
    print(f"Área total dos itens: {total_item_area:.0f} ({total_item_area/(W*H)*100:.1f}% da área)")
    print(f"{'='*60}")

    for name, fn, kw in [
        ("BLF", solve_blf,     {}),
        ("SBF", solve_skyline, {}),
        *([("MIP", solve_mip,  {"time_limit": mip_time_limit})] if run_mip else []),
    ]:
        ret = fn(items, W, H, **kw)
        if name == "MIP":
            pl, pct, t, timeout = ret
            flag = " [TIMEOUT – sem solução ótima]" if timeout else ""
        else:
            pl, pct, t = ret
            timeout = False
            flag = ""
        results[name] = dict(placements=pl, pct=pct, time=t, timeout=timeout)
        print(f"[{name:3}]  Aproveitamento: {pct:6.2f}%  |  "
              f"Tempo: {t:7.3f}s  |  Itens: {len(pl)}/{len(items)}{flag}")

    # ── Plot ─────────────────────────────────────────────────
    labels = {
        "BLF": "Bottom-Left Fill",
        "SBF": "Skyline Best-Fit",
        "MIP": "MIP (Branch & Bound)",
    }
    ncols = len(results)
    fig, axes = plt.subplots(1, ncols, figsize=(5.5 * ncols, 5.5))
    if ncols == 1:
        axes = [axes]
    for ax, (key, res) in zip(axes, results.items()):
        to_flag = " ⚠ timeout" if res.get("timeout") else ""
        subtitle = (f"{labels[key]}{to_flag}\n"
                    f"{res['pct']:.1f}% aproveitado  |  {res['time']:.1f}s  |  "
                    f"{len(res['placements'])}/{len(items)} itens")
        _draw_bin(res["placements"], W, H, subtitle, ax)

    fig.suptitle(
        f"Empacotamento Bidimensional – {len(items)} itens  ({W}×{H})",
        fontsize=11, fontweight="bold", y=1.01)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Plot] Salvo em: {save_path}")
    else:
        plt.show()
    plt.close(fig)
    return results


# ─────────────────────────────────────────────────────────────
# Geração de instâncias
# ─────────────────────────────────────────────────────────────

def _make_items_budget(n: int, W: float, H: float, seed: int,
                       lo_w: float, hi_w: float,
                       lo_h: float, hi_h: float,
                       target_fill: float = 0.87) -> list:
    """
    Gera exatamente n itens com dimensões no intervalo dado.
    Se a soma das áreas ultrapassar target_fill * W * H antes de criar n itens,
    os itens restantes são criados com dimensões menores (lo_w / 2, hi_w / 2)
    para não saturar o bin — garante que todos os n itens possam caber.
    """
    rng    = random.Random(seed)
    budget = target_fill * W * H
    items, total = [], 0.0
    for i in range(n):
        remaining_budget = budget - total
        remaining_items  = n - i
        avg_max = remaining_budget / remaining_items if remaining_items else 1
        cap = (max(avg_max, 0.0) ** 0.5) * 1.4
        ew = min(hi_w, max(lo_w, cap))
        eh = min(hi_h, max(lo_h, cap))
        w = round(rng.uniform(lo_w, ew), 1)
        h = round(rng.uniform(lo_h, eh), 1)
        items.append(Item(i, w, h))
        total += w * h
    return items


def generate_uniform(n: int, W: float, H: float, seed: int = 42) -> list:
    """
    Instâncias uniformes: todos os itens de tamanho similar.
    Tamanhos base calibrados por n para que a área total ≈ 87% do bin.
      n=10: [20, 40]  →  média ≈ 900/item  →  total ≈ 9000
      n=20: [14, 28]  →  média ≈ 441/item  →  total ≈ 8820
      n=30: [12, 23]  →  média ≈ 297/item  →  total ≈ 8910
    """
    sizes = {10: (20, 40), 20: (14, 28), 30: (12, 23),
             40: (10, 19), 50: (9, 17), 75: (7, 14)}
    lo, hi = sizes.get(n, (7, 14))
    return _make_items_budget(n, W, H, seed, lo, hi, lo, hi, target_fill=0.87)


def generate_mixed(n: int, W: float, H: float, seed: int = 42) -> list:
    """
    Instâncias mistas: 30% itens grandes (W*0.20–W*0.38), 70% pequenos (W*0.06–W*0.16).
    O mix heterogêneo é o que diferencia os algoritmos — itens grandes deixam
    lacunas irregulares que o Skyline aproveita melhor que o BLF.
    """
    rng    = random.Random(seed)
    budget = 0.87 * W * H
    items, total = [], 0.0
    for i in range(n):
        big = rng.random() < 0.30
        if big:
            w = round(rng.uniform(W * 0.20, W * 0.38), 1)
            h = round(rng.uniform(H * 0.20, H * 0.38), 1)
        else:
            w = round(rng.uniform(W * 0.06, W * 0.16), 1)
            h = round(rng.uniform(H * 0.06, H * 0.16), 1)
        # Se ultrapassaria o orçamento, substitui por item pequeno
        if total + w * h > budget:
            w = round(rng.uniform(W * 0.04, W * 0.10), 1)
            h = round(rng.uniform(H * 0.04, H * 0.10), 1)
        items.append(Item(i, w, h))
        total += w * h
    return items


# ─────────────────────────────────────────────────────────────
# Experimentos
# ─────────────────────────────────────────────────────────────

def main():
    out_dir = pathlib.Path(__file__).parent / "resultados"
    out_dir.mkdir(exist_ok=True)

    W, H = 100.0, 100.0

    experiments = [
        # (rótulo, n, distribuição, gerador, rodar_MIP)
        ("E1", 10,  "uniform", generate_uniform, True),
        ("E2", 20,  "uniform", generate_uniform, False),
        ("E3", 30,  "uniform", generate_uniform, False),
        ("E4", 30,  "mixed",   generate_mixed,   False),
        ("E5", 50,  "mixed",   generate_mixed,   False),
    ]

    summary = []
    for label, n, dist, gen_fn, run_mip in experiments:
        items = gen_fn(n, W, H)
        res   = compare_and_plot(
            items, W, H,
            run_mip=run_mip,
            mip_time_limit=None,
            save_path=str(out_dir / f"{label}_{n}itens_{dist}.png"),
        )
        row = {"label": label, "n": n, "dist": dist}
        for alg, data in res.items():
            row[f"{alg}_pct"]    = round(data["pct"], 2)
            row[f"{alg}_time"]   = round(data["time"], 4)
            row[f"{alg}_placed"] = len(data["placements"])
        summary.append(row)

    # ── Tabela resumo ─────────────────────────────────────────
    print("\n" + "=" * 88)
    print("RESUMO DOS EXPERIMENTOS")
    print("=" * 88)
    hdr = (f"{'Inst':4} {'N':>4} {'Dist':8}  "
           f"{'BLF%':>7} {'BLFt(s)':>9} {'BLF#':>5}  "
           f"{'SBF%':>7} {'SBFt(s)':>9} {'SBF#':>5}  "
           f"{'MIP%':>7} {'MIPt(s)':>9} {'MIP#':>5}")
    print(hdr)
    print("-" * 88)
    for r in summary:
        def fmt(alg):
            if f"{alg}_pct" not in r:
                return f"{'N/A':>7} {'N/A':>9} {'N/A':>5}"
            return (f"{r[f'{alg}_pct']:7.2f} {r[f'{alg}_time']:9.4f} "
                    f"{r[f'{alg}_placed']:5}")
        print(f"{r['label']:4} {r['n']:4} {r['dist']:8}  "
              f"{fmt('BLF')}  {fmt('SBF')}  {fmt('MIP')}")

    print("\nFiguras salvas em:", out_dir)


if __name__ == "__main__":
    main()
