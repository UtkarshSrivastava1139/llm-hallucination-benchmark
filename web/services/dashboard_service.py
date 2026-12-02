from web.services.analytics_service import AnalyticsService


class DashboardService:
    def __init__(self, db_path: str | None = None) -> None:
        self.analytics = AnalyticsService(db_path=db_path)
        self.repository = self.analytics.repository

    def get_dashboard(self) -> dict:
        return self.analytics.get_overview()
