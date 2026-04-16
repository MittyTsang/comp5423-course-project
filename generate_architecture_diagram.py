from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def add_box(ax, x, y, w, h, text, fc, ec="#3c3c3c", fontsize=11, lw=1.4):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.015",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color="#1f1f1f")


def add_arrow(ax, p1, p2, color="#4c4c4c", lw=1.6, style="-|>", rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            p1,
            p2,
            arrowstyle=style,
            mutation_scale=12,
            linewidth=lw,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
        )
    )


def main():
    out_dir = Path("results") / "presentation_assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title
    ax.text(
        0.5,
        0.968,
        "Figure: Vision-Integrated Diagnostic Orchestrator (Dynamic Retrieval + Cached Reports)",
        ha="center",
        va="center",
        fontsize=16,
        weight="bold",
        color="#1a1a1a",
    )

    # Section A: Inputs
    ax.text(0.06, 0.90, "A. Multimodal Inputs", fontsize=12, weight="bold", color="#2b2b2b")
    add_box(ax, 0.04, 0.77, 0.2, 0.10, "Clinical Case Text\n(history, exam, question)", "#e8f1ff")
    add_box(ax, 0.28, 0.77, 0.2, 0.10, "CT / X-ray References\n(case-level image keys)", "#e8f1ff")
    add_box(ax, 0.52, 0.77, 0.2, 0.10, "Image Repository\n(real/synthetic medical images)", "#e8f1ff")

    # Section B: Vision report pathway
    ax.text(0.06, 0.67, "B. Imaging Report Pathway", fontsize=12, weight="bold", color="#2b2b2b")
    add_box(ax, 0.04, 0.53, 0.22, 0.10, "Runtime Retrieval Gate\n\"Need imaging evidence?\"", "#fff3d8")
    add_box(ax, 0.31, 0.53, 0.18, 0.10, "Dynamic VLM Parsing\n(image -> report text)", "#e5f7e9")
    add_box(ax, 0.54, 0.53, 0.18, 0.10, "Cached Report Store\n(precomputed for collaboration)", "#e5f7e9")
    add_box(ax, 0.77, 0.53, 0.19, 0.10, "Unified Imaging Evidence\n(normalized report snippet)", "#e5f7e9")

    # Section C: Case construction and orchestration
    ax.text(0.06, 0.43, "C. Diagnostic Orchestration", fontsize=12, weight="bold", color="#2b2b2b")
    add_box(ax, 0.04, 0.29, 0.26, 0.10, "Case Assembler\n(text + optional imaging evidence)", "#ffeccc")
    add_box(ax, 0.35, 0.29, 0.41, 0.10, "Multi-Agent Diagnostic Core\nHypothesis -> Test Selection -> Final Diagnosis -> Judge", "#ffe3e3")
    add_box(ax, 0.80, 0.29, 0.16, 0.10, "Per-case Outputs\naccuracy + tokens", "#efe7ff")

    # Section D: Evaluation layer
    ax.text(0.06, 0.20, "D. Evaluation & Reporting", fontsize=12, weight="bold", color="#2b2b2b")
    add_box(ax, 0.04, 0.07, 0.29, 0.10, "Evidence-Use Tracing\nct_used / xray_used / both_used", "#f3f8ff")
    add_box(ax, 0.37, 0.07, 0.29, 0.10, "Paired Benchmarking\nbaseline vs vision-integrated", "#f3f8ff")
    add_box(ax, 0.70, 0.07, 0.26, 0.10, "PPT-ready Findings\nperformance + cost + case-level evidence", "#f3f8ff")

    # Main flow arrows
    add_arrow(ax, (0.14, 0.77), (0.15, 0.63))
    add_arrow(ax, (0.38, 0.77), (0.15, 0.63), rad=0.08)
    add_arrow(ax, (0.62, 0.77), (0.40, 0.63), rad=-0.12)
    add_arrow(ax, (0.15, 0.53), (0.40, 0.53))
    add_arrow(ax, (0.15, 0.53), (0.63, 0.53), rad=-0.08)  # Cached-path branch
    add_arrow(ax, (0.49, 0.53), (0.77, 0.53))
    add_arrow(ax, (0.72, 0.53), (0.77, 0.53))
    add_arrow(ax, (0.86, 0.53), (0.17, 0.39), rad=0.22)
    add_arrow(ax, (0.17, 0.29), (0.35, 0.34))
    add_arrow(ax, (0.76, 0.34), (0.80, 0.34))
    add_arrow(ax, (0.88, 0.29), (0.19, 0.17), rad=-0.18)
    add_arrow(ax, (0.88, 0.29), (0.52, 0.17), rad=-0.06)
    add_arrow(ax, (0.88, 0.29), (0.83, 0.17), rad=0.0)
    add_arrow(ax, (0.33, 0.12), (0.37, 0.12))
    add_arrow(ax, (0.66, 0.12), (0.70, 0.12))

    # Explanatory labels
    ax.text(0.34, 0.59, "Dynamic path", fontsize=10, color="#2f6f3e")
    ax.text(0.56, 0.59, "Cache path (current experiments)", fontsize=10, color="#2f6f3e")
    ax.text(0.08, 0.245, "Optional imaging evidence is injected only when triggered.", fontsize=10, color="#4a4a4a")
    ax.text(0.08, 0.022, "Note: The design supports online image parsing; precomputed reports are an efficiency optimization, not a conceptual shortcut.", fontsize=10, color="#2f2f2f")

    # Export
    png_path = out_dir / "system_architecture_paper_style.png"
    svg_path = out_dir / "system_architecture_paper_style.svg"
    fig.savefig(png_path, dpi=320, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {png_path}")
    print(f"Saved: {svg_path}")


if __name__ == "__main__":
    main()
