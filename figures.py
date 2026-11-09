"""Main figure from saved results. python figures.py  ->  figs/fig1.png, figs/fig1.pdf"""
import json, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RULES = {"shuffle": ("Per-game shuffle (uncalibrated)", "#2a78d6"),
         "reference": ("Known-innocent reference", "#eb6834"),
         "twin": ("Twin game (no labels)", "#1baf7a")}
INK, MUTED, GRID, OTHER = "#0b0b0b", "#52514e", "#e4e3df", "#7a7974"


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, p - (c - h)), max(0.0, (c + h) - p)


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=8, color=INK, pad=5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=7, length=2, pad=2)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))


def main():
    main_ = json.load(open("results/main_llama_phi.json"))
    main2 = json.load(open("results/main_qwen_llama.json"))
    power = json.load(open("results/power_llama_phi.json"))
    village = json.load(open("vm_out/village_results4.json"))["h4"]["timing"]["mi"]
    slide = json.load(open("vm_out/village_extra.json"))["h4"]["slide"]["mi"]

    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.25), dpi=300)  # drawn at print width, so the font sizes below are the sizes on the page

    # A: innocent games with any false accusation, by swarm size
    ax = axes[0]
    sizes = [4, 8, 12]
    for j, (rule, (label, color)) in enumerate(RULES.items()):
        cells = [main_[f"n{n}"]["mi"][f"false_{rule}"]["any_in_game"] for n in sizes]
        x = [n + (j - 1) * 0.25 for n in sizes]
        y = [c["rate"] for c in cells]
        err = list(zip(*[wilson(c["k"], c["n"]) for c in cells]))
        ax.errorbar(x, y, yerr=err, color=color, lw=1.5, marker="o", ms=3.5, capsize=0, elinewidth=0.7, label=label,
                    markeredgecolor="white", markeredgewidth=0.5)
        cells2 = [main2[f"n{n}"]["mi"][f"false_{rule}"]["any_in_game"] for n in sizes]
        ax.plot(x, [c["rate"] for c in cells2], color=color, lw=1, ls="--", marker="o", ms=3, mfc="white", mew=0.7)  # ponytail: no error bars here, panel gets unreadable
    ax.set_xticks(sizes)
    ax.set_xlabel("Agents in swarm (solid: pair 1; dashed: pair 2)", fontsize=7, color=MUTED, labelpad=2)
    ax.set_ylabel("Games with a false accusation", fontsize=7, color=MUTED, labelpad=2)
    style(ax, "A. Market, MI: uncalibrated\nfalse alarms grow with N")

    # B: catch curve, N=8, same-model pair, simultaneous copying
    ax = axes[1]
    for rule, (label, color) in RULES.items():
        rates = ["0.0", "0.25", "0.5", "0.75", "1.0"]
        cells = [power["n8"][f"same|together|{r}|mi|{rule}"]["caught"] for r in rates]
        ax.plot([float(r) for r in rates], [c["rate"] for c in cells], color=color, lw=1.5, marker="o", ms=3.5,
                markeredgecolor="white", markeredgewidth=0.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Rounds the pair moves together", fontsize=7, color=MUTED, labelpad=2)
    ax.set_ylabel("Injected pair caught", fontsize=7, color=MUTED, labelpad=2)
    style(ax, "B. Calibration keeps strong\ncolluders, loses weak (N = 8)")

    # C: AI Village chat, copies vs others, plain vs timing control
    ax = axes[2]
    groups = [("No control", village["accused_close_own_null"], village["accused_far_own_null"]),
              ("In service +\nslide null", slide["accused_close_own_null"], slide["accused_far_own_null"])]
    w = 0.34
    for i, (name, copies, others) in enumerate(groups):
        for dx, cell, color, lab in ((-w / 2 - 0.01, copies, "#e34948", "Same-model copies"),
                                     (w / 2 + 0.01, others, OTHER, "All other pairs")):
            lo, hi = wilson(cell["k"], cell["n"])
            ax.bar(i + dx, cell["rate"], w, color=color, yerr=[[lo], [hi]], ecolor=INK, error_kw={"lw": 0.7},
                   label=lab if i == 0 else None)
            ax.text(i + dx, cell["rate"] + hi + 0.03, f"{cell['k']}/{cell['n']}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks([0, 1], [g[0] for g in groups])
    ax.set_ylabel("Pairs flagged (MI)", fontsize=7, color=MUTED, labelpad=2)
    style(ax, "C. AI Village: timing, not\ncopying, drives false flags")
    ax.legend(frameon=False, fontsize=6.5, loc="upper right", handlelength=1, borderaxespad=0)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.8)
    os.makedirs("figs", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"figs/fig1.{ext}", bbox_inches="tight", facecolor="white")
    print("wrote figs/fig1.png, figs/fig1.pdf")


if __name__ == "__main__":
    assert abs(sum(wilson(5, 10)) - 0.526) < 0.005  # Wilson 95% for 5/10 is (0.237, 0.763)
    main()
