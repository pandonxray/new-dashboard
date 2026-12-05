from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from .analysis_service import DashboardAnalysisService


mcp = FastMCP(
    "New Dashboard Analytics",
    instructions=(
        "Read-only analytics access to the local propylene industry dashboard and its Excel workbook. "
        "Call list_metrics before analysis when an exact metric_id is unknown. "
        "Use source:metric metric_ids to avoid ambiguity. The workbook reloads automatically after it changes."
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
) -> dict:
    """读取一个指标的日度时间序列、元数据和最新变化；日期使用YYYY-MM-DD。"""
    return service.get_series(
        metric=metric,
        source=source,
        start_date=start_date,
        end_date=end_date,
        limit=limit,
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
    """按交割月份查询 L/PP 篮子减 MOPJ 折人民币的价差。L 权重 0–100%，PP 自动取余。"""
    return service.get_polymer_mopj_curve(l_percent, as_of_date)


@mcp.tool()
def monthly_research(family: str | None = None, group: str = "market", first_month: str = "01",
                     second_month: str | None = None, l_percent: int = 50,
                     as_of_date: str | None = None, limit: int = 120) -> dict:
    """列品种或固定头寸，查同月报价或自定义月差、六期结构及逐月变化。group 为 market 或 position。"""
    return service.monthly_research(family, group, first_month, second_month, l_percent, as_of_date, limit)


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
