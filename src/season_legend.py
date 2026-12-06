"""Interactive Plotly year legends, with the same visible series used for PNG exports."""

import hashlib
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

import pandas as pd
import plotly
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from .chart_factory import CurveEnd, label_curve_ends
from .research_charts import update_season_reference


@st.cache_resource
def _component_files(template):
    folder = tempfile.TemporaryDirectory(prefix="trade-season-")
    root = Path(folder.name)
    (root / "index.html").write_text(template, encoding="utf-8")
    shutil.copyfile(Path(plotly.__file__).parent / "package_data" / "plotly.min.js", root / "plotly.min.js")
    return folder


def visible_season(fig, hidden):
    if not hidden:
        return fig
    view = go.Figure(fig)
    view.layout.shapes = [shape for shape in view.layout.shapes if shape.name != "season_asof"]
    annual = {}
    for trace in view.data:
        if str(trace.legendgroup).isdigit():
            trace.visible = "legendonly" if trace.legendgroup in hidden else True
            if trace.showlegend is not False and trace.visible is True:
                annual[trace.legendgroup] = pd.Series(trace.y, dtype=float)

    # Reference bands and mean should describe the years remaining on screen.
    current = str((view.layout.meta or {}).get("season_current", ""))
    include_current = view.layout.meta.get("season_reference") == "all"
    history = pd.DataFrame({k: v for k, v in annual.items() if include_current or k != current})
    for trace in view.data:
        if trace.legendgroup == "mean":
            trace.visible = not history.empty
            if trace.visible:
                trace.y = history.mean(axis=1)
        elif trace.legendgroup in ("decile", "iqr"):
            trace.visible = len(history.columns) >= (1 if include_current else 3)
            if trace.visible:
                trace.y = history.quantile(trace.meta["quantile"], axis=1)

    ends = [CurveEnd(**{**end, "date": pd.Timestamp(end["date"])})
            for end in view.layout.meta.get("season_ends", []) if end["group"] in annual]
    view.layout.annotations = [tag for tag in view.layout.annotations if not str(tag.name).isdigit()]
    if annual:
        values = pd.concat(annual.values(), ignore_index=True).dropna()
        if ends:
            label_curve_ends(view, ends, values.min(), values.max())
        else:
            view.update_yaxes(range=None, autorange=True)
    else:
        view.update_yaxes(range=[0, 1], showticklabels=False)
        view.add_annotation(text="点击图例中的年份显示曲线", x=.5, y=.5, xref="paper", yref="paper", showarrow=False)
    if view.layout.meta.get("season_title"):
        update_season_reference(view, hidden="season_thirds" in hidden)
        if view.layout.meta.get("season_card_header"):
            view.update_layout(title_text="")
            view.layout.annotations = [a for a in view.layout.annotations if a.name != "season_thirds"]
    return view


def show_chart(fig, key, config=None):
    if not (fig.layout.meta or {}).get("season_current"):
        st.plotly_chart(fig, use_container_width=True, theme=None, key=key, config=config or {})
        return fig
    token = hashlib.sha256(fig.to_json().encode()).hexdigest()[:16]
    state = st.session_state.get(key) or {}
    groups = {t.legendgroup for t in fig.data if str(t.legendgroup).isdigit() or t.legendgroup == "season_thirds"}
    hidden = set(state.get("hidden", ())) & groups if state.get("chart") == token else set()
    view = visible_season(fig, hidden)
    template = Path(__file__).with_name("season_legend.html").read_text(encoding="utf-8")
    render = components.declare_component("trade_season_legend", path=_component_files(template).name)
    render(figure=view.to_json(), chart=token, hidden=sorted(hidden), config=config or {},
           key=key, default=None)
    return view


def freeze_season(artifact, view):
    if view is artifact.fig:
        return artifact
    # A pinned selection is a standalone figure. Hidden years stay out of its legend.
    frozen = go.Figure(view)
    frozen.data = tuple(t for t in frozen.data if t.visible not in ("legendonly", False))
    digest = hashlib.sha256(frozen.to_json().encode()).hexdigest()[:16]
    return replace(artifact, fig=frozen, chart_id=f"research_{digest}")
