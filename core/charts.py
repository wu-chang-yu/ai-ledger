"""Plotly 圖表與衝動消費短句提醒（帳本色票與共用版型）。"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from core.labels_zh import (
    AMOUNT_TIER_ORDER,
    AMOUNT_TIER_ZH,
    CLEAN_CATEGORY_ZH,
    IMPULSE_CLASS_ORDER,
    IMPULSE_CLASS_ZH,
    IMPULSE_TRIGGER_ZH,
    NECESSITY_TIER_ORDER,
    NECESSITY_TIER_ZH,
    SPENDING_FREQUENCY_ORDER,
    SPENDING_FREQUENCY_ZH,
    TIME_OF_DAY_ORDER,
    TIME_OF_DAY_ZH,
    WEEKDAY_ZH,
    to_zh,
)

# 帳本固定色票
COLOR_PAPER = "#F7F8F6"
COLOR_INK = "#1F2A44"
COLOR_RED = "#C8102E"
COLOR_PENCIL = "#8A8F98"
COLOR_GRID = "#DDE2E8"
COLOR_GREEN = "#4E7A5A"

INK_SCALE = ["#DCE1EA", "#8E99AE", "#1F2A44"]
HEAT_INK_SCALE = [[0.0, COLOR_PAPER], [1.0, COLOR_INK]]
HEAT_RED_SCALE = [[0.0, COLOR_PAPER], [1.0, COLOR_RED]]

IMPULSE_COLOR_MAP: dict[str, str] = {
    "日常必要": COLOR_INK,
    "計畫中的想要": COLOR_PENCIL,
    "衝動消費": COLOR_RED,
}

NECESSITY_COLOR_MAP: dict[str, str] = {
    "必要": COLOR_GREEN,
    "想要": COLOR_RED,
}

# 共用 Plotly template：白底、細格線、鉛筆色座標字、無邊框
LEDGER_PLOTLY_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Noto Sans TC, Microsoft JhengHei, sans-serif",
            size=13,
            color=COLOR_INK,
        ),
        title=dict(
            font=dict(
                family="Huninn, Noto Sans TC, sans-serif",
                size=16,
                color=COLOR_INK,
            ),
            x=0.0,
            xanchor="left",
            y=0.96,
            yanchor="top",
        ),
        xaxis=dict(
            showgrid=False,
            showline=False,
            zeroline=False,
            tickfont=dict(color=COLOR_PENCIL, size=12),
            title=dict(font=dict(color=COLOR_PENCIL, size=12)),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=COLOR_GRID,
            gridwidth=1,
            showline=False,
            zeroline=True,
            zerolinecolor=COLOR_GRID,
            zerolinewidth=1,
            tickfont=dict(color=COLOR_PENCIL, size=12),
            title=dict(font=dict(color=COLOR_PENCIL, size=12)),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            font=dict(color=COLOR_INK, size=12),
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=20, r=20, t=78, b=28),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor=COLOR_GRID,
            font=dict(color=COLOR_INK, size=12),
        ),
    )
)
pio.templates["ledger"] = LEDGER_PLOTLY_TEMPLATE


def _apply_common_layout(fig: go.Figure, height: int = 370) -> go.Figure:
    fig.update_layout(template="ledger", height=height)
    return fig


def chart_category_distribution(df: pd.DataFrame, currency: str = "NT$") -> go.Figure:
    """1. 消費品項類別分布（單色墨水深淺）。"""
    work = df.copy()
    work["類別"] = work["clean_category"].map(lambda v: to_zh(CLEAN_CATEGORY_ZH, v))
    agg = (
        work.groupby("類別", as_index=False)
        .agg(總金額=("amount_clean", "sum"), 筆數=("amount_clean", "count"))
        .sort_values("總金額", ascending=True)
    )
    fig = px.bar(
        agg,
        x="總金額",
        y="類別",
        orientation="h",
        text=agg["總金額"].map(lambda x: f"{currency}{x:,.0f}"),
        hover_data={"筆數": True, "總金額": ":,.1f"},
        title="各類別花費",
        color="總金額",
        color_continuous_scale=INK_SCALE,
    )
    fig.update_layout(
        coloraxis_showscale=False,
        xaxis_title=f"總金額 ({currency})",
        yaxis_title="",
    )
    fig.update_xaxes(showgrid=True, gridcolor=COLOR_GRID)
    fig.update_yaxes(showgrid=False)
    fig.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0)
    return _apply_common_layout(fig, height=390)


def chart_necessity_split(df: pd.DataFrame, currency: str = "NT$") -> go.Figure:
    """2. 必要 vs 想要（綠格 vs 紅筆）。"""
    work = df.copy()
    order_zh = [NECESSITY_TIER_ZH[k] for k in NECESSITY_TIER_ORDER]
    work["必要層級"] = work["necessity_tier"].map(lambda v: to_zh(NECESSITY_TIER_ZH, v))
    agg = work.groupby("必要層級", as_index=False).agg(
        總金額=("amount_clean", "sum"),
        筆數=("amount_clean", "count"),
    )
    fig = px.pie(
        agg,
        names="必要層級",
        values="總金額",
        hole=0.56,
        category_orders={"必要層級": order_zh},
        color="必要層級",
        color_discrete_map=NECESSITY_COLOR_MAP,
        title=f"必要與想要比例 ({currency})",
        hover_data=["筆數"],
    )
    fig.update_traces(
        textinfo="label+percent",
        textposition="inside",
        marker=dict(line=dict(color="#FFFFFF", width=2)),
    )
    return _apply_common_layout(fig, height=340)


def chart_frequency_type(df: pd.DataFrame, currency: str = "NT$") -> go.Figure:
    """3. 消費規律性型態分布（墨水深淺）。"""
    work = df.copy()
    order_zh = [SPENDING_FREQUENCY_ZH[k] for k in SPENDING_FREQUENCY_ORDER]
    work["規律性型態"] = work["spending_frequency_type"].map(
        lambda v: to_zh(SPENDING_FREQUENCY_ZH, v)
    )
    agg = work.groupby("規律性型態", as_index=False).agg(
        總金額=("amount_clean", "sum"),
        筆數=("amount_clean", "count"),
    )
    fig = px.bar(
        agg,
        x="規律性型態",
        y="筆數",
        color="規律性型態",
        category_orders={"規律性型態": order_zh},
        text="筆數",
        hover_data={"總金額": ":,.1f"},
        title="消費頻率型態",
        color_discrete_map={
            "通勤日常": COLOR_INK,
            "偶爾一次": "rgba(31, 42, 68, 0.58)",
            "固定帳單": "rgba(31, 42, 68, 0.32)",
        },
    )
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="筆數")
    fig.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0)
    return _apply_common_layout(fig, height=350)


def chart_amount_tier(df: pd.DataFrame, currency: str = "NT$") -> go.Figure:
    """4. 消費金額級距分布（墨水單色）。"""
    work = df.copy()
    order_zh = [AMOUNT_TIER_ZH[k] for k in AMOUNT_TIER_ORDER]
    work["金額級距"] = work["amount_tier"].map(lambda v: to_zh(AMOUNT_TIER_ZH, v))
    agg = work.groupby("金額級距", as_index=False).agg(
        筆數=("amount_clean", "count"),
        總金額=("amount_clean", "sum"),
    )
    fig = px.bar(
        agg,
        x="金額級距",
        y="筆數",
        category_orders={"金額級距": order_zh},
        text="筆數",
        hover_data={"總金額": ":,.1f"},
        title=f"單筆金額區間 ({currency})",
        color="筆數",
        color_continuous_scale=INK_SCALE,
    )
    fig.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="筆數")
    fig.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0)
    return _apply_common_layout(fig, height=350)


def chart_monthly_trend(df: pd.DataFrame, currency: str = "NT$") -> go.Figure:
    """5. 每月消費與衝動分類趨勢。"""
    work = df.copy()
    work["年月"] = pd.to_datetime(work["date_ist"]).dt.strftime("%Y-%m")
    work["分類"] = work["impulse_class"].map(lambda v: to_zh(IMPULSE_CLASS_ZH, v))
    order_zh = [IMPULSE_CLASS_ZH[k] for k in IMPULSE_CLASS_ORDER]
    agg = (
        work.groupby(["年月", "分類"], as_index=False)["amount_clean"]
        .sum()
        .rename(columns={"amount_clean": "金額"})
    )
    fig = px.bar(
        agg,
        x="年月",
        y="金額",
        color="分類",
        category_orders={"分類": order_zh},
        color_discrete_map=IMPULSE_COLOR_MAP,
        barmode="stack",
        title="每月花費趨勢",
    )
    fig.update_layout(xaxis_title="", yaxis_title=f"金額 ({currency})", xaxis_tickangle=-35)
    fig.update_traces(marker_line_width=0)
    return _apply_common_layout(fig, height=390)


def chart_time_weekday_heatmap(df: pd.DataFrame, metric: str = "count") -> go.Figure:
    """時段 × 星期熱力圖（一般用 紙→墨水；衝動比例用 紙→紅筆）。"""
    work = df.copy()
    tod_order_zh = [TIME_OF_DAY_ZH[k] for k in TIME_OF_DAY_ORDER]
    dow_order_zh = [WEEKDAY_ZH[i] for i in range(7)]

    work["時段"] = work["time_of_day"].map(lambda v: to_zh(TIME_OF_DAY_ZH, v))
    work["星期"] = work["day_of_week"].astype(int).map(lambda d: WEEKDAY_ZH.get(d, str(d)))

    if metric == "amount":
        piv = work.pivot_table(
            index="時段", columns="星期", values="amount_clean", aggfunc="sum", fill_value=0.0
        )
        title = "什麼時候花最多（金額）"
        fmt = ".0f"
        colorscale = HEAT_INK_SCALE
    elif metric == "impulsive_rate":
        piv = (
            work.pivot_table(
                index="時段", columns="星期", values="is_impulsive", aggfunc="mean", fill_value=0.0
            )
            * 100.0
        )
        title = "什麼時候最容易衝動（比例 %）"
        fmt = ".0f"
        colorscale = HEAT_RED_SCALE
    else:
        piv = work.pivot_table(
            index="時段", columns="星期", values="amount_clean", aggfunc="count", fill_value=0
        )
        title = "什麼時候最常花錢（筆數）"
        fmt = "d"
        colorscale = HEAT_INK_SCALE

    piv = piv.reindex(index=tod_order_zh, columns=dow_order_zh, fill_value=0)
    z_vals = piv.values
    text_vals = [[f"{v:{fmt}}" for v in row] for row in z_vals]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=dow_order_zh,
            y=tod_order_zh,
            text=text_vals,
            texttemplate="%{text}",
            colorscale=colorscale,
            xgap=2,
            ygap=2,
            hovertemplate="星期：%{x}<br>時段：%{y}<br>數值：%{z:.1f}<extra></extra>",
        )
    )
    fig.update_layout(title=title, xaxis_title="", yaxis_title="")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _apply_common_layout(fig, height=380)


def chart_impulse_trend(df: pd.DataFrame, currency: str = "NT$") -> go.Figure:
    """衝動消費每月金額與佔比趨勢。"""
    work = df.copy()
    work["年月"] = pd.to_datetime(work["date_ist"]).dt.strftime("%Y-%m")
    monthly = work.groupby("年月", as_index=False).agg(
        總支出=("amount_clean", "sum"),
        衝動金額=("amount_clean", lambda s: s[work.loc[s.index, "is_impulsive"] == 1].sum()),
        總筆數=("is_impulsive", "count"),
        衝動筆數=("is_impulsive", "sum"),
    )
    monthly["衝動筆數佔比(%)"] = (
        (monthly["衝動筆數"] / monthly["總筆數"].replace(0, 1)) * 100.0
    ).round(1)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=monthly["年月"],
            y=monthly["衝動金額"],
            name=f"衝動金額 ({currency})",
            marker_color=COLOR_RED,
            opacity=0.88,
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=monthly["年月"],
            y=monthly["衝動筆數佔比(%)"],
            name="衝動佔比 (%)",
            mode="lines+markers",
            line=dict(color=COLOR_INK, width=2.5),
            marker=dict(color=COLOR_INK, size=6),
        ),
        secondary_y=True,
    )
    fig.update_layout(title="每月衝動消費變化", xaxis_tickangle=-35)
    fig.update_yaxes(title_text=f"金額 ({currency})", secondary_y=False, gridcolor=COLOR_GRID)
    fig.update_yaxes(title_text="佔比 (%)", range=[0, 100], secondary_y=True, showgrid=False)
    return _apply_common_layout(fig, height=370)


def chart_trigger_breakdown(df: pd.DataFrame, include_essential: bool = False) -> go.Figure:
    """衝動消費常見原因統計（紅筆色）。"""
    records: list[dict[str, object]] = []
    for _, row in df.iterrows():
        raw = str(row.get("impulse_triggers", "") or "")
        for tag in [p.strip() for p in raw.split("|") if p.strip()]:
            if not include_essential and tag == "Essential_Need":
                continue
            records.append(
                {
                    "原因": to_zh(IMPULSE_TRIGGER_ZH, tag),
                    "金額": float(row.get("amount_clean", 0.0) or 0.0),
                }
            )

    if not records:
        fig = go.Figure()
        fig.update_layout(title="沒有非必要的消費原因資料")
        return _apply_common_layout(fig, height=340)

    trig_df = pd.DataFrame(records)
    agg = (
        trig_df.groupby("原因", as_index=False)
        .agg(次數=("金額", "count"), 金額=("金額", "sum"))
        .sort_values("次數", ascending=True)
    )
    fig = px.bar(
        agg,
        x="次數",
        y="原因",
        orientation="h",
        text="次數",
        hover_data={"金額": ":,.1f"},
        title="為什麼會買（原因統計）",
        color_discrete_sequence=[COLOR_RED],
    )
    fig.update_layout(xaxis_title="出現次數", yaxis_title="")
    fig.update_xaxes(showgrid=True, gridcolor=COLOR_GRID)
    fig.update_yaxes(showgrid=False)
    fig.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0)
    return _apply_common_layout(fig, height=370)


def chart_impulse_score_hist(df: pd.DataFrame) -> go.Figure:
    """衝動分數 (0–100) 分布。"""
    work = df.copy()
    work["分類"] = work["impulse_class"].map(lambda v: to_zh(IMPULSE_CLASS_ZH, v))
    order_zh = [IMPULSE_CLASS_ZH[k] for k in IMPULSE_CLASS_ORDER]
    fig = px.histogram(
        work,
        x="impulse_score",
        color="分類",
        nbins=20,
        category_orders={"分類": order_zh},
        color_discrete_map=IMPULSE_COLOR_MAP,
        title="衝動分數分布",
    )
    fig.add_vline(
        x=55,
        line_dash="dash",
        line_color=COLOR_RED,
        annotation_text="衝動門檻 55 分",
        annotation_position="top right",
        annotation_font_color=COLOR_RED,
    )
    fig.update_layout(xaxis_title="衝動分數", yaxis_title="筆數")
    return _apply_common_layout(fig, height=350)


def chart_impulse_by_dimension(df: pd.DataFrame, dim: str) -> go.Figure:
    """依時段／星期／類別比較衝動比例（紅筆色）。"""
    work = df.copy()
    if dim == "time_of_day":
        order = [TIME_OF_DAY_ZH[k] for k in TIME_OF_DAY_ORDER]
        work["維度"] = work["time_of_day"].map(lambda v: to_zh(TIME_OF_DAY_ZH, v))
        title = "各時段衝動比例"
    elif dim == "day_of_week":
        order = [WEEKDAY_ZH[i] for i in range(7)]
        work["維度"] = work["day_of_week"].astype(int).map(lambda d: WEEKDAY_ZH.get(d, str(d)))
        title = "星期幾最容易衝動"
    else:
        work["維度"] = work["clean_category"].map(lambda v: to_zh(CLEAN_CATEGORY_ZH, v))
        order = None
        title = "各類別衝動比例"

    agg = work.groupby("維度", as_index=False).agg(
        總筆數=("is_impulsive", "count"),
        衝動筆數=("is_impulsive", "sum"),
        衝動金額=("amount_clean", lambda s: s[work.loc[s.index, "is_impulsive"] == 1].sum()),
    )
    agg["衝動比例(%)"] = ((agg["衝動筆數"] / agg["總筆數"].replace(0, 1)) * 100.0).round(1)
    if order is None:
        agg = agg.sort_values("衝動比例(%)", ascending=False)

    fig = px.bar(
        agg,
        x="維度",
        y="衝動比例(%)",
        category_orders={"維度": order} if order else None,
        text=agg["衝動比例(%)"].map(lambda v: f"{v:.0f}%"),
        hover_data={"衝動筆數": True, "總筆數": True, "衝動金額": ":,.0f"},
        title=title,
        color_discrete_sequence=[COLOR_RED],
    )
    fig.update_layout(xaxis_title="", yaxis_title="衝動比例 (%)")
    fig.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0)
    return _apply_common_layout(fig, height=340)


def generate_impulse_insights(df: pd.DataFrame, currency: str = "NT$") -> list[str]:
    """用口語短句整理衝動消費提醒，像朋友一樣抓出重點。"""
    if df.empty:
        return ["還沒有資料。記一筆，或先載入範例資料看看。"]

    imp_df = df[df["is_impulsive"] == 1]
    if imp_df.empty:
        return [
            f"這 {len(df)} 筆紀錄裡沒有衝動消費，花錢節奏很穩。",
            "偶爾買想要的東西前，只要留意有沒有比平常貴太多就好。",
        ]

    insights: list[str] = []
    imp_cnt = len(imp_df)
    total_amt = float(df["amount_clean"].sum())
    imp_amt = float(imp_df["amount_clean"].sum())
    amt_share = (imp_amt / total_amt * 100.0) if total_amt > 0 else 0.0

    # 1. 最常見的類別（口語提醒）
    top_cat = (
        imp_df.groupby("clean_category")["amount_clean"]
        .agg(["count", "sum"])
        .sort_values(["count", "sum"], ascending=False)
    )
    if not top_cat.empty:
        cat_code = str(top_cat.index[0])
        cat_cnt = int(top_cat.iloc[0]["count"])
        cat_sum = float(top_cat.iloc[0]["sum"])
        cat_zh = to_zh(CLEAN_CATEGORY_ZH, cat_code)
        if cat_code == "Treats_Snacks_Drinks":
            insights.append(
                f"飲料和點心錢有點多，光這一項就佔了 {cat_cnt} 筆衝動消費（{currency}{cat_sum:,.0f}）。"
            )
        else:
            insights.append(
                f"「{cat_zh}」最容易手滑，共有 {cat_cnt} 筆（{currency}{cat_sum:,.0f}）。"
            )

    # 2. 週末 / 夜間分析
    weekend_night = imp_df[
        (imp_df["is_weekend"] == 1)
        | (imp_df["hour_ist"] >= 21)
        | (imp_df["hour_ist"] <= 4)
    ]
    if not weekend_night.empty:
        wn_pct = len(weekend_night) / imp_cnt * 100.0
        wn_amt_pct = (
            (float(weekend_night["amount_clean"].sum()) / imp_amt * 100.0) if imp_amt > 0 else 0.0
        )
        insights.append(
            f"週末或晚上 9 點後最容易衝動，佔了衝動筆數的 {wn_pct:.0f}%（金額佔 {wn_amt_pct:.0f}%）。"
        )

    # 3. 數位支付
    digital_imp = imp_df[imp_df["payment_channel_type"] == "Digital_Bank_UPI"]
    if not digital_imp.empty:
        dig_pct = len(digital_imp) / imp_cnt * 100.0
        insights.append(
            f"有 {dig_pct:.0f}% 的衝動消費都是數位支付，刷太順手時可以試著改用現金。"
        )

    # 4. 同日連買
    burst_cnt = int(
        imp_df["impulse_triggers"].astype(str).str.contains("Same_Day_Want_Burst").sum()
    )
    if burst_cnt > 0:
        insights.append(
            f"其中 {burst_cnt} 筆是在同一天連續買了不只一樣想要的東西，買完第一樣先等十分鐘。"
        )

    # 5. 總結比例
    insights.append(
        f"這段期間共有 {imp_cnt} 筆衝動消費，合計 {currency}{imp_amt:,.0f}（佔總支出 {amt_share:.0f}%）。"
    )
    return insights
