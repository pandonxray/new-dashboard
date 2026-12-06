from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from .analysis_service import DashboardAnalysisService


mcp = FastMCP(
    "New Dashboard Analytics",
    instructions=(
        "Read-only analytics access to the local propylene industry dashboard and its Excel workbook. "
        "Call list_metrics before analysis when an exact metric_id is unknown. "
        "Use source:metric metric_ids to avoid ambiguity. For V6 reports start with list_report_charts, "
        "then get_report_chart. For daily rankings use get_daily_movers. The workbook reloads after it changes."
    ),
    json_response=True,
)
service = DashboardAnalysisService()


@mcp.tool()
def dashboard_status() -> dict:
    """检查工作簿路径、更新时间、加载时间以及各数据板块的覆盖范围。"""
    return service.status()


@mcp.tool()
def reload_dashboard_data() -> dict:
    """强制重新读取Excel工作簿；通常无需调用，因为文件变化后会自动重载。"""
    return service.reload()


@mcp.tool()
def list_metrics(
    source: str | None = None,
    category: str | None = None,
    search: str | None = None,
    limit: int = 200,
) -> dict:
    """检索看板指标目录，可按数据板块、二级类别或名称关键词过滤。"""
    return service.list_metrics(source=source, category=category, search=search, limit=limit)


@mcp.tool()
def get_series(
    metric: str,
    source: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    limit: int = 500,
    quote_years: list[int] | None = None,
) -> dict:
    """读取指标序列、元数据和变化。quote_years 可选 1–10 个年份，返回筛选日期内各年实际报价及末值。"""
    return service.get_series(
        metric=metric,
        source=source,
        start_date=start_date,
        end_date=end_date,
        limit=limit, quote_years=quote_years,
    )


@mcp.tool()
def analyze_series(
    metric: str,
    source: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    lookback_observations: int = 1250,
    seasonal_years: int = 5,
) -> dict:
    """分析单个指标，返回近期变化、历史分位、ZScore、波动率、回撤、VaR/ES和季节性定位。"""
    return service.analyze_series(
        metric=metric,
        source=source,
        start_date=start_date,
        end_date=end_date,
        lookback_observations=lookback_observations,
        seasonal_years=seasonal_years,
    )


@mcp.tool()
def compare_series(
    metrics: list[str],
    start_date: str | None = None,
    end_date: str | None = None,
    lookback_observations: int = 500,
) -> dict:
    """对比2至10个指标，返回各自快照、水平相关性和变化相关性矩阵。"""
    return service.compare_series(
        metrics=metrics,
        start_date=start_date,
        end_date=end_date,
        lookback_observations=lookback_observations,
    )


@mcp.tool()
def get_polymer_mopj_curve(l_percent: int = 50, as_of_date: str | None = None) -> dict:
    """按交割月份查询 L+PP-MOPJ 价差。L 权重 0–100%，PP 自动取余。"""
    return service.get_polymer_mopj_curve(l_percent, as_of_date)


@mcp.tool()
def monthly_research(family: str | None = None, group: str = "market", first_month: str = "01",
                     second_month: str | None = None, l_percent: int = 50,
                     as_of_date: str | None = None, limit: int = 120,
                     quote_years: list[int] | None = None, structure_view: str = "rolling") -> dict:
    """查品种或固定头寸的月价、自定义月差、最多七期结构。group 取 market 或 position。quote_years 可选 1–10 年的实际报价。structure_view 取 rolling 或 fixed。"""
    return service.monthly_research(family, group, first_month, second_month, l_percent, as_of_date, limit, quote_years, structure_view)


@mcp.tool()
def list_report_charts(report: str = "weekly") -> dict:
    """列出 V6 周报 weekly 或日报 daily 的固定模板，返回章节、图名及可查询的 chart_id。"""
    return service.list_report_charts(report)


@mcp.tool()
def get_report_chart(chart_id: str, l_percent: int = 50, as_of_date: str | None = None,
                     structure_view: str = "rolling", season_start_date: str | None = None,
                     season_end_date: str | None = None, season_months: tuple[int, int] | None = None) -> dict:
    """按图号取周报或日报图的数据、口径和质量提示。支持历史截止日、L 权重 0–100，结构横轴取 rolling 或 fixed。
    结构图返回逐月值。季节图默认最近五个有报价年份，可用 season_start_date、season_end_date 取自定义区间，
    season_months 如 [4, 9] 对比各年4月至9月。研究图返回头寸监控、周变化贡献或同日估值。
    """
    return service.get_report_chart(chart_id, l_percent, as_of_date, structure_view,
                                    season_start_date, season_end_date, season_months)


@mcp.tool()
def get_daily_movers(window: int = 1, as_of_date: str | None = None) -> dict:
    """查询截止日的 1、5 或 20 个有效报价期异动。按单位和报价日分组，每行含实际起止日。"""
    return service.get_daily_movers(window, as_of_date)


@mcp.tool()
def get_pp_powder_prices(
    region: str | None = None,
    grade: str | None = None,
    as_of_date: str | None = None,
    lookback_observations: int = 30,
) -> dict:
    """查询PP粉料的山东/华东区域最低价或牌号最低价；045会自动按45查询。"""
    return service.get_pp_powder_prices(
        region=region,
        grade=grade,
        as_of_date=as_of_date,
        lookback_observations=lookback_observations,
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
