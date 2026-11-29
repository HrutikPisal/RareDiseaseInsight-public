"""Generate architecture diagrams (PNG) for RareDiseaseInsight.

Usage:  python scripts/generate_architecture_diagrams.py
Output: docs/architecture/*.png (+ pictures/system_architecture.png for hero)
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "architecture"
PICTURES_DIR = ROOT / "pictures"
FIG_W_IN = 24.0
LIGHT_BG = "#FAFBFC"
DPI = 150

INK = "#1F2933"
MUTED = "#52606D"
# style -> (fill, edge, band tint)
PAL = {
    "client": ("#E3EEFB", "#2F6DB5", "#F3F8FE"),
    "api": ("#E0F4EC", "#1E8C6B", "#F1FAF6"),
    "orch": ("#EDE6FA", "#6B46B8", "#F7F4FD"),
    "agent": ("#F6F1FD", "#8A63D2", "#FFFFFF"),
    "llm": ("#FDEBD6", "#C9741A", "#FFF8F0"),
    "data": ("#E2F2E3", "#3B8A3E", "#F4FAF4"),
    "ext": ("#EEEEEE", "#6B6B6B", "#F8F8F8"),
    "obs": ("#FBE3E3", "#C0392B", "#FEF5F5"),
    "warn": ("#FFF3C4", "#B58900", "#FFFBEA"),
    "neutral": ("#FFFFFF", "#52606D", "#FFFFFF"),
}

_state = {"ptu": 1.0}


def canvas(w: float, h: float, title: str, subtitle: str):
    fig_h = FIG_W_IN * h / w
    fig, ax = plt.subplots(figsize=(FIG_W_IN, fig_h), dpi=DPI)
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    _state["ptu"] = FIG_W_IN * 72.0 / w  # points per data unit
    ax.text(w / 2, h - 2.3, title, ha="center", va="center", fontsize=27, fontweight="bold", color=INK)
    ax.text(w / 2, h - 4.9, subtitle, ha="center", va="center", fontsize=13.5, color=MUTED)
    return fig, ax


def _u(pt: float) -> float:
    """Convert a font size in points to data units."""
    return pt / _state["ptu"]


def band(ax, x, y, w, h, label, style, strip=True):
    fc, ec, tint = PAL[style]
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=tint, ec=ec, lw=1.2, zorder=1)
    )
    if strip:
        ax.add_patch(
            FancyBboxPatch((x, y), 8.4, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=1.2, zorder=2)
        )
        ax.text(
            x + 4.2, y + h / 2, label, rotation=90, ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=ec, linespacing=1.3, zorder=3,
        )


FS = 1.18  # global font scale for text inside boxes


def box(ax, x, y, w, h, title, body="", style="neutral", fs_t=12, fs_b=9.6, ls="-", lw=1.7, zorder=3, top=False):
    fc, ec, _ = PAL[style]
    fs_t, fs_b = fs_t * FS, fs_b * FS
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec, lw=lw, ls=ls, zorder=zorder)
    )
    if top:
        ax.text(x + w / 2, y + h - _u(fs_t) * 0.6, title, ha="center", va="top",
                fontsize=fs_t, fontweight="bold", color=INK, zorder=zorder + 1)
    elif body:
        ax.text(x + w / 2, y + h - _u(fs_t) * 0.55, title, ha="center", va="top",
                fontsize=fs_t, fontweight="bold", color=INK, zorder=zorder + 1)
        ax.text(x + w / 2, y + h - _u(fs_t) * 2.0, body, ha="center", va="top",
                fontsize=fs_b, color=MUTED, linespacing=1.35, zorder=zorder + 1)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fs_t, fontweight="bold", color=INK, zorder=zorder + 1)


def diamond(ax, cx, cy, hw, hh, text, style="warn", fs=10.5):
    fc, ec, _ = PAL[style]
    fs *= 1.12
    ax.add_patch(Polygon([(cx - hw, cy), (cx, cy + hh), (cx + hw, cy), (cx, cy - hh)],
                         closed=True, fc=fc, ec=ec, lw=1.8, zorder=3))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=INK,
            linespacing=1.25, zorder=4)


def arrow(ax, p1, p2, color=INK, lw=2.2, ls="-", both=False, head=True, rad=0.0, z=6):
    style = "<|-|>" if both else ("-|>" if head else "-")
    ax.annotate(
        "", xy=p2, xytext=p1,
        arrowprops=dict(arrowstyle=style, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0,
                        mutation_scale=18, connectionstyle=f"arc3,rad={rad}"),
        zorder=z,
    )


def polyline(ax, pts, color=INK, lw=2.2, ls="-", end_arrow=True):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] if end_arrow else xs, ys[:-1] if end_arrow else ys, color=color, lw=lw, ls=ls,
            solid_capstyle="round", zorder=6)
    if end_arrow:
        arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls)
        ax.plot([pts[-2][0], pts[-1][0]], [pts[-2][1], pts[-1][1]], color=color, lw=lw, ls=ls, zorder=6)


def badge(ax, x, y, n, color="#111827"):
    ax.add_patch(Circle((x, y), 1.25, fc=color, ec="white", lw=1.6, zorder=9))
    ax.text(x, y, str(n), ha="center", va="center", fontsize=12, fontweight="bold", color="white", zorder=10)


def label(ax, x, y, text, fs=10, ha="left", color=INK, italic=False, bold=False):
    fs *= 1.12
    ax.text(x, y, text, ha=ha, va="center", fontsize=fs, color=color,
            fontstyle="italic" if italic else "normal", fontweight="bold" if bold else "normal",
            bbox=dict(fc="white", ec="none", pad=1.6, alpha=0.92), zorder=8)


def chip(ax, x, y, text, style="api", fs=10.4, h=3.3):
    w = len(text) * 0.435 + 2.4
    fc, ec, _ = PAL[style]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc="white", ec=ec, lw=1.3, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, zorder=4, family="DejaVu Sans Mono")
    return w


def save(fig, name, *, pictures_copy: str | None = None):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    fig.savefig(path, dpi=DPI, facecolor=LIGHT_BG, edgecolor="none")
    plt.close(fig)
    print("wrote", path)
    if pictures_copy:
        PICTURES_DIR.mkdir(parents=True, exist_ok=True)
        dest = PICTURES_DIR / pictures_copy
        shutil.copy2(path, dest)
        print("copied", dest)


def _diagram_stats() -> tuple[int, int]:
    catalog, featured = 525, 25
    try:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from services.disease_registry import registry_count
        from services.seed_loader import load_seed_diseases

        n = registry_count()
        if n > 0:
            catalog = n
        seeds = load_seed_diseases()
        if seeds:
            featured = len(seeds)
    except Exception:
        pass
    return catalog, featured


LIGHT_SECTION = {
    "entry": ("#EEF4FF", "#4F6BF6"),
    "route": ("#F3EEFF", "#7C3AED"),
    "multi": ("#ECFDF5", "#059669"),
    "crag": ("#FFF7ED", "#EA580C"),
    "synth": ("#F0FDF4", "#16A34A"),
    "infra": ("#F4F4F5", "#71717A"),
}


def canvas_light(w: float, h: float, title: str, subtitle: str = ""):
    fig_h = FIG_W_IN * h / w
    fig, ax = plt.subplots(figsize=(FIG_W_IN, fig_h), dpi=DPI)
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    ax.set_facecolor(LIGHT_BG)
    fig.patch.set_facecolor(LIGHT_BG)
    fig.subplots_adjust(0, 0, 1, 1)
    _state["ptu"] = FIG_W_IN * 72.0 / w
    ax.text(w / 2, h - 2.0, title, ha="center", va="center", fontsize=26, fontweight="bold", color=INK)
    if subtitle:
        ax.text(w / 2, h - 4.6, subtitle, ha="center", va="center", fontsize=12.5, color=MUTED)
    return fig, ax


def section_group(ax, x, y, w, h, title: str, kind: str = "multi", fs: float = 11.5):
    fill, edge = LIGHT_SECTION.get(kind, LIGHT_SECTION["multi"])
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=fill, ec=edge, lw=1.6, zorder=1
        )
    )
    ax.text(x + w / 2, y + h - 1.35, title, ha="center", va="top", fontsize=fs, fontweight="bold", color=edge, zorder=2)


# --------------------------------------------------------------------------------------
# 1. System architecture (light flow — JFIF layout, implemented labels)
# --------------------------------------------------------------------------------------
def diagram_system_flow_light():
    catalog_n, featured_n = _diagram_stats()
    W, H = 120, 92
    subtitle = (
        f"Multi-agent biomedical RAG · {catalog_n:,} Orphanet catalog · {featured_n} featured seeds · citation-grounded"
    )
    fig, ax = canvas_light(W, H, "RareDiseaseInsight — System Architecture", subtitle)

    # ---- ENTRY (left column)
    section_group(ax, 1.2, 14.5, 21.5, 72.5, "ENTRY · Client & API", "entry")
    box(ax, 3.0, 68.0, 18.0, 16.5, "Next.js 14", "Query · Trials · Watchlist\nStatus · Admin traces", "client", fs_t=11.2, fs_b=9.0)
    box(ax, 3.0, 49.5, 18.0, 16.0, "FastAPI", "api/main.py\nPOST /query/sync · SSE /query\n/query/with-document · feedback", "api", fs_t=11.0, fs_b=8.8)
    box(ax, 3.0, 31.5, 18.0, 15.5, "Document path", "Upload → parse → attach\ncontext to pipeline run", "client", fs_t=10.8, fs_b=8.6)

    # ---- ROUTE (top band)
    section_group(ax, 24.0, 74.5, 94.5, 12.5, "ROUTE · Intent planner + query_router (9 routes)", "route")
    box(ax, 26.0, 76.2, 42.0, 8.8, "query_router", "classify_query → route plan\ntrial | graph | SOC | patient | literature …", "orch", fs_t=11.2, fs_b=9.0)
    box(ax, 70.5, 76.2, 45.5, 8.8, "intent_planner", "Hybrid regex + Haiku when\nconfidence is low (HAIKU_MODEL)", "orch", fs_t=11.0, fs_b=8.8)

    # ---- MULTI-AGENT (center)
    section_group(ax, 24.0, 28.5, 94.5, 44.5, "MULTI-AGENT · Parallel retrieval & stores", "multi")
    agents = [
        (26.0, 58.5, 20.5, 11.5, "ResearchAgent", "Qdrant + connectors\nreformulate if thin hits"),
        (48.0, 58.5, 20.5, 11.5, "ScraperAgent", "Orphanet / web scrape\nRedis + html_archive"),
        (70.0, 58.5, 20.5, 11.5, "Graph retrieval", "Postgres entity graph\nGraphRAG expansion"),
        (92.0, 58.5, 24.0, 11.5, "ClinicalAgent v2", "Trials + eligibility fit\nrecruiting-first ranking"),
    ]
    for x0, y0, w0, h0, t, b in agents:
        box(ax, x0, y0, w0, h0, t, b, "agent", fs_t=10.4, fs_b=8.6)
    box(ax, 26.0, 44.5, 44.0, 11.5, "Connectors (services)", "PubMed · ClinicalTrials.gov · Orphanet\nOrphadata · FDA · NORD · arXiv", "ext", fs_t=10.2, fs_b=8.4)
    box(ax, 72.5, 44.5, 43.5, 11.5, "Vector + graph stores", f"Chroma ~{catalog_n:,} disease index\nQdrant featured corpus · Postgres graph + trials", "data", fs_t=10.2, fs_b=8.4)
    box(ax, 26.0, 30.5, 90.0, 11.5, "Orphanet catalog tiers", f"featured ({featured_n} seeds) → Qdrant + on-disk corpus\n"
        f"catalog ({catalog_n:,} registry) → live-first retrieval\nunknown → clarify / not_found paths", "data", fs_t=10.4, fs_b=8.6)

    # ---- CRAG
    section_group(ax, 24.0, 18.5, 46.0, 8.5, "PRE-SYNTHESIS · CRAG", "crag")
    box(ax, 26.0, 19.5, 42.0, 6.2, "CRAG grade", "Score evidence · weak → corrective_retrieve\nvery weak → crag_abstain", "warn", fs_t=10.6, fs_b=8.8)

    # ---- SYNTHESIS
    section_group(ax, 72.0, 18.5, 46.5, 8.5, "SYNTHESIS · Guardian", "synth")
    box(ax, 74.0, 19.5, 20.5, 6.2, "llm_synthesis", "Cited answer [source_id]\nprovider fallback chain", "llm", fs_t=10.2, fs_b=8.6)
    box(ax, 96.5, 19.5, 20.0, 6.2, "EvidenceVerificationAgent", "citation_guard · medical QA\noptional Haiku claim verify", "agent", fs_t=9.6, fs_b=8.2)

    # ---- INFRA footer
    section_group(ax, 1.2, 1.0, 117.3, 11.8, "INFRASTRUCTURE & OBSERVABILITY", "infra")
    infra = [
        ("Qdrant Cloud", "literature vectors"),
        ("Neon Postgres", "registry · graph · trials"),
        ("Upstash Redis", "cache · Celery broker"),
        ("Celery Beat", "ingest · digests"),
        ("Langfuse", "traces · spans · feedback"),
    ]
    ix = 3.5
    for t, b in infra:
        box(ax, ix, 2.3, 21.5, 7.8, t, b, "obs" if t == "Langfuse" else "data", fs_t=10.0, fs_b=8.4)
        ix += 23.2

    # ---- Numbered flow 1–9 (JFIF spine)
    arrow(ax, (12.0, 76.0), (26.0, 80.5), color="#4F6BF6", lw=2.4)
    badge(ax, 18.5, 79.0, 1, "#4F6BF6")
    label(ax, 19.8, 81.2, "① HTTP + JSON question", fs=9.2, color="#4F6BF6")

    arrow(ax, (48.0, 76.2), (12.0, 72.0), color="#7C3AED", lw=2.0, rad=0.15)
    badge(ax, 28.0, 75.5, 2, "#7C3AED")
    label(ax, 30.0, 77.0, "② clarify / not_found → client", fs=9.0, color="#7C3AED")

    arrow(ax, (68.0, 76.2), (48.0, 70.0), color="#7C3AED", lw=2.4)
    badge(ax, 58.0, 73.5, 3, "#7C3AED")
    label(ax, 59.5, 75.2, "③ agent_allocator → retrieve", fs=9.2, color="#7C3AED")

    arrow(ax, (36.5, 44.5), (36.5, 41.0), color="#059669", lw=2.0)
    arrow(ax, (47.0, 41.0), (47.0, 44.5), color="#059669", lw=2.0)
    badge(ax, 41.5, 42.5, 4, "#059669")
    label(ax, 43.0, 42.5, "④ connectors ↔ agents", fs=9.0, color="#059669")

    arrow(ax, (60.0, 30.5), (48.0, 25.5), color="#EA580C", lw=2.4)
    badge(ax, 54.0, 27.8, 5, "#EA580C")
    label(ax, 55.5, 29.2, "⑤ evidence → CRAG", fs=9.2, color="#EA580C")

    arrow(ax, (47.0, 22.6), (74.0, 22.6), color="#16A34A", lw=2.4)
    badge(ax, 60.0, 22.6, 6, "#16A34A")
    label(ax, 61.5, 24.2, "⑥ graded chunks → llm_synthesis", fs=9.0, color="#16A34A")

    arrow(ax, (94.5, 22.6), (96.5, 22.6), color="#16A34A", lw=2.2)
    badge(ax, 95.5, 22.6, 7, "#16A34A")
    label(ax, 97.0, 24.2, "⑦ cited draft → verify", fs=9.0, color="#16A34A")

    arrow(ax, (12.0, 68.0), (106.5, 22.6), color="#4F6BF6", lw=2.2, rad=-0.08)
    badge(ax, 14.0, 48.0, 8, "#4F6BF6")
    label(ax, 16.0, 49.5, "⑧ answer + sources + trials → UI", fs=9.0, color="#4F6BF6")

    arrow(ax, (60.0, 19.5), (60.0, 9.8), color="#71717A", lw=2.0, ls="--")
    badge(ax, 62.0, 14.5, 9, "#71717A")
    label(ax, 64.0, 14.5, "⑨ Langfuse trace + infra", fs=9.0, color="#71717A")

    save(fig, "01_system_architecture.png", pictures_copy="system_architecture.png")


# --------------------------------------------------------------------------------------
# 1b. System architecture (legacy band layout)
# --------------------------------------------------------------------------------------
def diagram_system():
    W, H = 120, 89
    fig, ax = canvas(W, H, "RareDiseaseInsight  -  System Architecture",
                     "From a user question to the LLM and the databases  |  citation-grounded rare-disease research assistant")

    # ---- Client
    band(ax, 1, 72.5, 118, 10, "CLIENT\nNext.js 14", "client")
    items = [
        ("Query page", "ask a question | Patient mode\nattach a visit summary"),
        ("Trials page", "stored trials per seed disease\nphase | status | NCT links"),
        ("Watchlist", "subscribe to disease digests\n(email + disease)"),
        ("Status page", "live health counts: Chroma\nQdrant | graph | pipeline layers"),
        ("Admin traces", "key-gated recent traces\nand agent metrics"),
    ]
    x = 12
    for t, b in items:
        box(ax, x, 74.0, 19, 6.9, t, b, "client")
        x += 19 + 2.5

    # ---- API
    band(ax, 1, 60, 118, 9.5, "API\nFastAPI", "api")
    ax.text(12, 67.6, "api/main.py  |  validates input (blank question -> 422)  |  CORS  |  X-Session-Id  |  starts and flushes the Langfuse trace  |  JSON-safe responses",
            fontsize=10.8, fontweight="bold", color=INK, va="center")
    cx = 12
    for t in ["POST /query/sync", "POST /query/with-document", "POST /feedback", "GET /trials/{disease}",
              "/watchlist  /digests", "GET /health", "/admin/traces  /admin/metrics"]:
        cx += chip(ax, cx, 61.5, t, "api") + 1.4

    # ---- Orchestration
    band(ax, 1, 33.5, 118, 23.5, "ORCHESTRATION\nLangGraph", "orch")
    ax.text(12, 55.2, "services/orchestrator.py  -  stateful graph; every node is traced as a span",
            fontsize=10.8, fontweight="bold", color=INK, va="center")
    nodes = [
        ("1  Route", "query_router + planner\ntrial | graph | SOC |\npatient | literature"),
        ("2  Parse", "disease_resolver\n(seed list > Chroma > LLM)\n+ patient context"),
        ("3  Retrieve", "agents run per route plan\nResearch | Graph |\nClinical | Scraper"),
        ("4  CRAG grade", "scores evidence quality\nweak > corrective loop\nvery weak > abstain"),
        ("5  Synthesize", "LLM writes the answer\nwith [source_id] tags\nprovider fallback"),
        ("6  QA verify", "citation_guard + medical\nQA checks; removes claims\nthe sources don't support"),
    ]
    nx, nw, ng = 11.8, 15.6, 2.3
    cents = []
    for i, (t, b) in enumerate(nodes):
        x0 = nx + i * (nw + ng)
        box(ax, x0, 44.4, nw, 8.7, t, b, "orch", fs_t=11.6, fs_b=9.3)
        cents.append(x0 + nw / 2)
        if i:
            arrow(ax, (x0 - ng + 0.1, 48.7), (x0 - 0.1, 48.7), color="#6B46B8", lw=2)

    agents = [
        (11.8, 19, "ResearchAgent", "Qdrant literature; live\nPubMed + connectors if <2 hits"),
        (33.2, 15, "Graph retrieval", "entity_nodes / edges\nGraphRAG expansion"),
        (50.6, 15.5, "ClinicalAgent", "trial fetch | eligibility\nparse | recruiting first"),
        (68.5, 15, "ScraperAgent", "HTML to text via\nRedis + html_archive"),
    ]
    for x0, w, t, b in agents:
        box(ax, x0, 35.0, w, 6.6, t, b, "agent", fs_t=10.6, fs_b=8.9)
    box(ax, 101.3, 35.0, 15.7, 6.6, "EvidenceVerificationAgent", "claim vs source check\nflags unverified answers", "agent", fs_t=10.6, fs_b=8.9)
    # bus from Retrieve node
    bus_y = 43.0
    ax.plot([cents[2], cents[2]], [44.4, bus_y], color="#8A63D2", lw=2, zorder=5)
    ax.plot([agents[0][0] + agents[0][1] / 2, agents[3][0] + agents[3][1] / 2], [bus_y, bus_y], color="#8A63D2", lw=2, zorder=5)
    for x0, w, *_ in agents:
        arrow(ax, (x0 + w / 2, bus_y), (x0 + w / 2, 41.6), color="#8A63D2", lw=2)
    arrow(ax, (107.2, 44.4), (107.2, 41.6), color="#8A63D2", lw=2)

    # ---- Data stores
    band(ax, 1, 12, 76, 19, "DATA\nSTORES", "data")
    bx, bw = [11.8, 33.6, 55.4], 20
    box(ax, bx[0], 22.3, bw, 7, "Qdrant Cloud", "literature chunks + bge vectors\n9,789 points | tier + date", "data")
    box(ax, bx[1], 22.3, bw, 7, "Postgres (Neon)", "entity graph: 967 nodes,\n996 edges | clinical trials", "data")
    box(ax, bx[2], 22.3, bw, 7, "Redis (Upstash)", "trace index | watchlist | digests\nHTML cache | Celery broker", "data")
    box(ax, bx[0], 13.8, bw, 7, "ChromaDB", "disease cards (Orphanet seed)\n8,399 docs | exact + semantic", "data")
    box(ax, bx[1], 13.8, bw, 7, "Local files", "data/pubmed JSON | html_archive\npre-vector corpus", "data")
    box(ax, bx[2], 13.8, bw, 7, "Embedding model", "BAAI/bge-base-en-v1.5\nlocal, loaded at API start", "data", ls="--")

    # ---- LLM
    band(ax, 78.5, 12, 40.5, 19, "", "llm", strip=False)
    ax.text(80.2, 29.4, "LLM LAYER  -  tools/llm_synthesis.py", fontsize=11.5, fontweight="bold", color="#9A5410", va="center")
    ax.text(80.2, 27.6, "ordered fallback: the first provider that answers wins", fontsize=9.4, color=MUTED, va="center", style="italic")
    provs = [("1  NVIDIA", "Nemotron-3 Ultra"), ("2  Google", "Gemini"), ("3  Hugging Face", "Inference API"),
             ("4  OpenAI", "chat model"), ("5  Anthropic", "Claude")]
    for i, (t, b) in enumerate(provs):
        r, c = divmod(i, 3)
        box(ax, 79.7 + c * 13.1, 20.4 - r * 6.9 + 0.0, 11.9, 5.4, t, b, "llm", fs_t=10.4, fs_b=9)
    box(ax, 79.7 + 2 * 13.1, 13.5, 11.9, 5.4, "Also uses LLM", "intent planner |\neligibility | claim check", "llm", fs_t=9.6, fs_b=8.4, ls="--")
    for c in range(2):
        arrow(ax, (79.7 + c * 13.1 + 11.95, 23.1), (79.7 + (c + 1) * 13.1 - 0.05, 23.1), color="#C9741A", lw=1.8)

    # ---- External + Observability
    band(ax, 1, 0.8, 76, 8.2, "EXTERNAL\nSOURCES", "ext")
    exts = [("PubMed", "NCBI E-utilities"), ("ClinicalTrials.gov", "v2 API"), ("Orphanet /\nOrphadata", ""),
            ("FDA Orphan |\nNORD", ""), ("arXiv |\npreprints", "")]
    ex = 11.8
    for t, b in exts:
        box(ax, ex, 2.0, 12.0, 5.6, t, b, "ext", fs_t=9.6 if "\n" in t else 10.4, fs_b=8.6)
        ex += 12.8
    band(ax, 78.5, 0.8, 40.5, 8.2, "", "obs", strip=False)
    box(ax, 80, 1.9, 37.5, 5.9, "Langfuse (observability)",
        "one trace per query | spans: route, retrieve, grade, LLM, QA\nscore user-thumbs | session id | latency + token cost", "obs", fs_t=11, fs_b=8.9)

    # ---- Arrows between layers
    arrow(ax, (30, 72.5), (30, 69.6), lw=2.6)
    badge(ax, 30, 71.0, 1)
    label(ax, 32.0, 71.0, "HTTP + JSON   (question, patient mode, X-Session-Id)", fs=10.2)
    arrow(ax, (30, 60), (30, 57.1), lw=2.6)
    badge(ax, 30, 58.55, 2)
    label(ax, 32.0, 58.55, "pipeline.run(question, patient context)", fs=10.2)
    arrow(ax, (104.5, 57.1), (104.5, 60.0), lw=2.6, color="#1E8C6B")
    arrow(ax, (104.5, 69.6), (104.5, 72.5), lw=2.6, color="#1E8C6B")
    badge(ax, 104.5, 58.55, 6, "#1E8C6B")
    label(ax, 102.8, 71.0, "answer + sources + trial matches + timing + trace_id", fs=10.2, ha="right", color="#1E8C6B")

    for ax_x in (21.3, 41.0, 52.0, 72.0):  # Research>Qdrant, Graph>Postgres, Clinical>Postgres, Scraper>Redis
        arrow(ax, (ax_x, 35.0), (ax_x, 29.4), lw=2.6, both=True, color="#3B8A3E")
    badge(ax, 21.3, 32.2, 3, "#3B8A3E")
    label(ax, 23.3, 32.2, "retrieve: vectors | graph | trials | cache", fs=9.8, color="#2D6A30")

    arrow(ax, (91.2, 44.4), (91.2, 31.0), lw=2.6, both=True, color="#C9741A")
    badge(ax, 91.2, 38.2, 4, "#C9741A")
    label(ax, 93.0, 38.2, "prompt + sources\nto LLM and back", fs=9.2, color="#9A5410")
    arrow(ax, (107.2, 35.0), (107.2, 31.0), lw=2.2, both=True, color="#C9741A", ls="--")
    badge(ax, 107.2, 33.0, 5, "#C9741A")

    arrow(ax, (30, 12), (30, 9.0), lw=2.4, both=True, color="#6B6B6B", ls="--")
    label(ax, 32.0, 10.5, "ingestion (offline) + live fetch for thin evidence", fs=9.8, color=MUTED)
    arrow(ax, (98, 12), (98, 7.8), lw=2.2, color="#C0392B", ls="--")
    label(ax, 100.0, 10.4, "spans + scores from every layer", fs=9.8, color="#C0392B")

    ax.text(60, 10.2, "", fontsize=1)
    save(fig, "01_system_architecture.png")


# --------------------------------------------------------------------------------------
# 2. Query pipeline flow
# --------------------------------------------------------------------------------------
def diagram_pipeline():
    W, H = 120, 84
    fig, ax = canvas(W, H, "Query Pipeline  -  LangGraph Flow",
                     "How one question travels through routing, retrieval, CRAG grading, synthesis and QA verification")
    C = {1: 14, 2: 36, 3: 58, 4: 80, 5: 102}
    R1, R2, R3 = 56, 37, 20

    box(ax, C[1] - 10, R1 - 4.5, 20, 9, "START", "user question + optional\npatient context", "client", fs_t=12, fs_b=9.4)
    box(ax, C[2] - 10, R1 - 4.5, 20, 9, "route", "query_router + intent_planner\npicks one of 7 routes", "orch", fs_b=9.4)
    box(ax, C[3] - 10, R1 - 4.5, 20, 9, "parse_query", "disease_resolver: seed list,\nChroma match, LLM fallback", "orch", fs_b=9.4)
    diamond(ax, C[4], R1, 11, 6.8, "disease\nresolved?")
    box(ax, C[5] - 10, R1 - 4.5, 20, 9, "retrieve", "run the agents allocated\nfor this route (parallel)", "orch", fs_b=9.4)
    box(ax, C[3] - 12.5 + 2, 66.8, 20, 6.3, "clarify", "symptoms only > ask follow-ups", "warn", fs_t=11, fs_b=9)
    box(ax, C[5] - 10 - 2, 66.8, 20, 6.3, "not_found", "'Disease name not found.'", "warn", fs_t=11, fs_b=9)
    arrow(ax, (C[1] + 10, R1), (C[2] - 10, R1))
    arrow(ax, (C[2] + 10, R1), (C[3] - 10, R1))
    arrow(ax, (C[3] + 10, R1), (C[4] - 11, R1))
    arrow(ax, (C[4] + 11, R1), (C[5] - 10, R1))
    label(ax, C[4] + 10.8, R1 + 1.6, "yes", fs=10.5, ha="center", bold=True)
    arrow(ax, (C[4] - 3, R1 + 5.0), (C[3] + 4.5, 66.8 - 0.1), color="#B58900")
    arrow(ax, (C[4] + 3, R1 + 5.0), (C[5] - 4.5, 66.8 - 0.1), color="#B58900")
    label(ax, C[3] + 8.4, 63.7, "symptoms, no disease", fs=9.4, ha="center", color="#8A6A00")
    label(ax, C[5] - 6.4, 63.7, "no match", fs=9.4, ha="center", color="#8A6A00")
    label(ax, C[5] + 9.2, 70.0, "END  (returns\nimmediately)", fs=9.4, ha="left", color=MUTED)
    label(ax, C[3] - 11.5, 70.0, "END", fs=9.4, ha="right", color=MUTED)

    # Grade
    arrow(ax, (C[5], R1 - 4.5), (C[5], R2 + 6.8))
    diamond(ax, C[5], R2, 11.5, 6.8, "CRAG grade\nevidence enough?")
    # Synthesize
    box(ax, C[4] - 10, R2 - 4.5, 20, 9, "synthesize", "LLM drafts a cited answer\n(NVIDIA > Gemini > HF > ...)", "llm", fs_b=9.4)
    arrow(ax, (C[5] - 11.5, R2), (C[4] + 10, R2), color="#C9741A")
    label(ax, C[5] - 13.7, R2 + 1.6, "ok", fs=10.5, ha="center", bold=True)
    # QA decision
    diamond(ax, C[3], R2, 11, 6.8, "run QA?")
    arrow(ax, (C[4] - 10, R2), (C[3] + 11, R2))
    box(ax, C[2] - 10, R2 - 4.5, 20, 9, "evidence_verification", "EvidenceVerificationAgent: claims vs sources\ncitation_guard, medical checks", "agent", fs_b=9.4)
    arrow(ax, (C[3] - 11, R2), (C[2] + 10, R2), color="#6B46B8")
    label(ax, C[3] - 13.2, R2 + 1.6, "yes", fs=10.5, ha="center", bold=True)
    # skip QA
    box(ax, C[3] - 10, R3 - 4, 20, 8, "skip_evidence_verification", "high-confidence cached\nanswer: verification not needed", "neutral", fs_t=11, fs_b=9)
    arrow(ax, (C[3], R2 - 6.8), (C[3], R3 + 4))
    label(ax, C[3] + 2.5, R2 - 9.6, "no", fs=10.5, ha="left", bold=True)
    # corrective loop
    box(ax, C[5] - 10, R3 - 4, 20, 8, "corrective_retrieve", "widen query + live fetch", "warn", fs_t=11, fs_b=9.2)
    arrow(ax, (C[5] - 3.5, R2 - 6.0), (C[5] - 3.5, R3 + 4), color="#B58900")
    arrow(ax, (C[5] + 3.5, R3 + 4), (C[5] + 3.5, R2 - 6.0), color="#B58900")
    label(ax, C[5] - 5.0, R2 - 9.2, "weak", fs=9.8, ha="right", color="#8A6A00", bold=True)
    label(ax, C[5] + 5.2, R2 - 9.2, "re-grade (loop)", fs=9.8, ha="left", color="#8A6A00")
    # abstain
    box(ax, C[4] - 10, R3 - 4, 20, 8, "crag_abstain", "'insufficient evidence'\nmessage, QA skipped", "warn", fs_t=11, fs_b=9.2)
    arrow(ax, (C[5] - 8.5, R2 - 3.2), (C[4] + 4, R3 + 4), color="#B58900")
    label(ax, C[4] + 14.5, R3 + 11.2, "very weak > abstain", fs=9.8, ha="center", color="#8A6A00", bold=True)

    # Response bar
    box(ax, 8, 2.4, 86, 7.4, "Response JSON",
        "answer | sources | disease card | trial matches | patient context | QA flags | pipeline timing | trace_id", "client", fs_t=12.5, fs_b=10)
    arrow(ax, (C[2] - 4, R2 - 4.5), (C[2] - 4, 9.8), color="#6B46B8")
    arrow(ax, (C[3], R3 - 4), (C[3], 9.8), color=MUTED)
    arrow(ax, (C[4], R3 - 4), (C[4], 9.8), color="#B58900")
    arrow(ax, (C[3] - 11 + 0.0, R2 - 0.0), (C[3] - 11, R2), head=False)
    ax.text(C[2] - 2.5, 28.3, "also to END", fontsize=9, color=MUTED, va="center", ha="left")
    ax.text(97, 6.1, "rendered by the Next.js\nQuery page (sources,\ntrial cards, timing,\nthumbs feedback)", fontsize=9.6, color=MUTED, va="center", ha="left", linespacing=1.3)
    arrow(ax, (94.2, 6.1), (96.4, 6.1), color=MUTED, lw=2)

    # Route panel
    box(ax, 2, 12.5, 22.5, 29.8, "7 query routes", "", "orch", fs_t=12, top=True)
    routes = ["cached_disease_answer", "needs_literature_retrieval", "needs_trial_match_v2",
              "needs_graph_retrieval", "needs_patient_guidance", "needs_clarification", "treatment SOC"]
    for i, r in enumerate(routes):
        ax.text(3.2, 37.0 - i * 3.3, r, fontsize=9.6, color=INK, va="center", family="DejaVu Sans Mono")
    ax.text(3.2, 14.9, "agent_allocator maps each\nroute to the agents that run", fontsize=9.4, color=MUTED, va="center", style="italic")

    ax.text(60, 78.0, "", fontsize=1)
    save(fig, "02_query_pipeline_flow.png")


# --------------------------------------------------------------------------------------
# 3. Ingestion + background jobs
# --------------------------------------------------------------------------------------
def diagram_ingestion():
    W, H = 120, 78
    fig, ax = canvas(W, H, "Data Ingestion & Background Jobs",
                     "How literature, trials and disease knowledge get into the databases - and how digests stay fresh")

    # columns headers
    cols = [(2, 22, "1  SOURCES"), (29, 24, "2  CONNECTORS"), (58, 31, "3  PROCESSING"), (94, 24, "4  STORES")]
    for x, w, t in cols:
        ax.text(x + w / 2, 68.2, t, ha="center", va="center", fontsize=14, fontweight="bold", color=MUTED)

    # Sources
    srcs = ["PubMed (NCBI)", "ClinicalTrials.gov", "Orphanet / Orphadata", "FDA orphan designations", "NORD", "arXiv | preprints"]
    ys = [60.5, 53.5, 46.5, 39.5, 32.5, 25.5]
    for t, y in zip(srcs, ys):
        box(ax, 2, y - 2.6, 22, 5.2, t, "", "ext", fs_t=10.6)
    # Connectors
    box(ax, 29, 31.0, 24, 33.5, "connectors/", "", "api", fs_t=12.5, top=True)
    cons = ["pubmed.py", "clinicaltrials.py", "orphanet.py", "orphadata_bulk.py", "fda_orphan.py", "nord.py", "arxiv.py | preprints.py"]
    for i, t in enumerate(cons):
        ax.text(30.4, 58.4 - i * 3.5, t, fontsize=10, color=INK, va="center", family="DejaVu Sans Mono")
    ax.text(30.4, 33.8, "common interface (base.py)", fontsize=9.6, color=MUTED, va="center", style="italic")
    for y in ys:
        arrow(ax, (24, y), (29, y), lw=1.8)
    # Envelope
    box(ax, 29, 14.5, 24, 12.5, "DocumentEnvelope", "normalized record:\nsource_id | text | URL | date\nevidence tier | freshness TTL", "api", fs_t=11.5, fs_b=9.2)
    arrow(ax, (41, 31.0), (41, 27.0), lw=2.4)

    # Processing chain
    steps = [
        ("clean + chunk", "pipelines/prevector_pipeline.py\nchunking.py | source TTLs"),
        ("contextualize (optional)", "adds document context to each\nchunk; currently OFF"),
        ("RAPTOR summaries", "hierarchical summaries for long\ndocs (>= 1,500 tokens); ON"),
        ("embed + de-duplicate", "BAAI/bge-base-en-v1.5\nSHA-256 hash skips duplicates"),
    ]
    py = 62.0
    for i, (t, b) in enumerate(steps):
        yy = py - i * 10.0
        box(ax, 58, yy - 4.4, 31, 8.8, t, b, "orch", fs_t=11.6, fs_b=10.2, ls="--" if i == 1 else "-")
        if i:
            arrow(ax, (73.5, yy + 5.6), (73.5, yy + 4.4), lw=2.2, color="#6B46B8")
    polyline(ax, [(53, 20.8), (56.0, 20.8), (56.0, 62.0), (58, 62.0)], color=INK)

    # Graph building
    box(ax, 58, 14.5, 31, 12.5, "Entity graph build", "entity_linker + normalizer +\nontology_lookup; scripts/\nbuild_disease_graph.py", "orch", fs_t=11.2, fs_b=9.2)
    polyline(ax, [(53, 18.5), (58, 18.5)], color=INK)

    # Stores
    box(ax, 94, 54.2, 24, 11.3, "Qdrant Cloud", "literature chunks + vectors\n9,789 points", "data", fs_t=11.5, fs_b=9.4)
    box(ax, 94, 41.2, 24, 11.3, "ChromaDB", "disease cards loaded from\nthe Orphanet seed | 8,399 docs", "data", fs_t=11.5, fs_b=9.4)
    box(ax, 94, 28.2, 24, 11.3, "Postgres (Neon)", "entity_nodes 967 | edges 996\nclinical trials table", "data", fs_t=11.5, fs_b=9.4)
    box(ax, 94, 15.2, 24, 11.3, "Local files", "raw data/pubmed JSON\npre-vector corpus (JSONL)", "data", fs_t=11.5, fs_b=9.4)
    polyline(ax, [(89, 32.0), (91.2, 32.0), (91.2, 59.0), (94, 59.0)], color="#3B8A3E", lw=2.4)
    polyline(ax, [(89, 20.8), (92.6, 20.8), (92.6, 33.8), (94, 33.8)], color="#3B8A3E", lw=2.4)

    # Scheduler band
    band(ax, 2, 0.8, 116, 10.8, "", "obs", strip=False)
    ax.text(3.5, 9.6, "BACKGROUND JOBS  -  Celery worker + Beat (scheduler/cron_jobs.py), broker = Redis", fontsize=11.2, fontweight="bold", color="#9B2D22", va="center")
    jobs = [
        ("scheduled ingest", "refresh seed diseases\nfrom the connectors"),
        ("digest_jobs.py", "re-run the pipeline, diff vs last\ndigest (SHA-256 + keyword diff)"),
        ("watchlist", "email + disease subscriptions\nstored in Redis"),
        ("cache upkeep", "HTML cache TTL cleanup\ntrace-index retention"),
    ]
    jx = 3.5
    for t, b in jobs:
        box(ax, jx, 1.7, 27.0, 6.3, t, b, "obs", fs_t=10.6, fs_b=8.9)
        jx += 28.6
    ax.text(60, 74.0, "", fontsize=1)
    save(fig, "03_ingestion_and_jobs.png")


# --------------------------------------------------------------------------------------
# 4. End-to-end sequence
# --------------------------------------------------------------------------------------
def diagram_sequence():
    W, H = 120, 97
    fig, ax = canvas(W, H, "End-to-End Request Sequence",
                     "One question from the browser to the LLM and the databases and back  (example: 'What is Fabry disease?')")
    lanes = [
        ("User", 8, "client", 11), ("Next.js UI", 22, "client", 11), ("FastAPI", 36, "api", 11),
        ("Orchestrator\n(LangGraph)", 52, "orch", 13), ("Data stores\nQdrant | Chroma\nPostgres", 68, "data", 13),
        ("LLM provider", 84, "llm", 12), ("EvidenceVerificationAgent", 98, "agent", 11), ("Langfuse", 111, "obs", 11),
    ]
    top, bottom = 84.4, 8.6
    for name, x, st, w in lanes:
        box(ax, x - w / 2, top, w, 5.4, name, "", st, fs_t=10.2)
        ax.plot([x, x], [top, bottom], color=PAL[st][1], lw=1.4, ls=(0, (5, 4)), zorder=2)
    U, UI, API, ORCH, DB, LLM, QA, LF = 8, 22, 36, 52, 68, 84, 98, 111

    def msg(n, y, x1, x2, text, color=INK, dashed=False):
        arrow(ax, (x1, y), (x2, y), color=color, ls="--" if dashed else "-", lw=2.2)
        sgn = 1 if x2 > x1 else -1
        badge(ax, x1 + sgn * 2.0, y, n, color)
        label(ax, (x1 + x2) / 2 + sgn * 0.9, y + 1.9, text, fs=9.6, ha="center")

    def selfcall(n, y, x, text, color=INK):
        ax.plot([x, x + 3.4, x + 3.4], [y + 0.9, y + 0.9, y - 0.9], color=color, lw=2, zorder=6)
        arrow(ax, (x + 3.4, y - 0.9), (x + 0.1, y - 0.9), color=color)
        badge(ax, x - 2.0, y, n, color)
        label(ax, x + 4.6, y, text, fs=9.6)

    y, dy = 80.6, 4.15
    rows = [
        ("m", U, UI, "types the question", INK, False),
        ("m", UI, API, "POST /query/sync + X-Session-Id", INK, False),
        ("s", API, None, "validate input, start Langfuse trace", INK, False),
        ("m", API, ORCH, "pipeline.run(question)", INK, False),
        ("s", ORCH, None, "route (planner) + parse: resolve the disease", INK, False),
        ("m", ORCH, DB, "retrieve: vectors, disease card, graph, trials", "#3B8A3E", False),
        ("m", DB, ORCH, "chunks + relevance scores", "#3B8A3E", True),
        ("s", ORCH, None, "CRAG grade: ok | corrective loop | abstain", INK, False),
        ("m", ORCH, LLM, "prompt + numbered sources (provider fallback)", "#C9741A", False),
        ("m", LLM, ORCH, "cited answer  [source_id]", "#C9741A", True),
        ("m", ORCH, QA, "verify each claim against its source", "#8A63D2", False),
        ("m", QA, ORCH, "flags + removed unsupported claims", "#8A63D2", True),
        ("m", ORCH, LF, "spans: route, retrieve, grade, LLM, QA", "#C0392B", True),
        ("m", ORCH, API, "result: answer, sources, trials", INK, True),
        ("m", API, UI, "JSON + trace_id", "#1E8C6B", True),
        ("m", UI, U, "renders answer, sources, trial cards", "#1E8C6B", True),
        ("m", UI, API, "thumbs: POST /feedback", "#C0392B", False),
        ("m", API, LF, "score: user-thumbs, linked to trace_id", "#C0392B", True),
    ]
    for i, (kind, a, b, text, color, dashed) in enumerate(rows, start=1):
        if kind == "s":
            selfcall(i, y, a, text, color)
        else:
            msg(i, y, a, b, text, color, dashed)
        y -= dy

    box(ax, 6, 0.9, 108, 5.6, "Example timing  (Fabry definition question, measured live)",
        "Synthesis (LLM) 43.6 s   |   ResearchAgent 32.2 s   |   EvidenceVerificationAgent 9.5 s   |   total pipeline 126.5 s   |   LLM providers tried in order; first that answers wins",
        "warn", fs_t=11, fs_b=9.8)
    save(fig, "04_end_to_end_sequence.png")

if __name__ == "__main__":
    diagram_system_flow_light()
    diagram_pipeline()
    diagram_ingestion()
    diagram_sequence()

