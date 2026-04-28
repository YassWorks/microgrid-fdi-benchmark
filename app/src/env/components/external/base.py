from app.src.env.components.base import BaseComponent


class BaseExternalDataComponent(BaseComponent):
    """Base class for external data components. Implement step(ctx) for data output."""

    def __init__(self, name: str, config=None):
        super().__init__(name, type="external", config=config)


class BasePriceDataComponent(BaseExternalDataComponent):
    """Base class for price data components. Implement step(ctx) for price output."""

    pass


class BaseWeatherDataComponent(BaseExternalDataComponent):
    """Base class for weather data components. Implement step(ctx) for weather output."""

    pass
