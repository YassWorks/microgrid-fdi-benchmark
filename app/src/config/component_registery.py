from app.src.env.components.external.pricing import PriceData
from app.src.env.components.external.weather import WeatherData
from app.src.env.components.generation.chp import CHPProduction
from app.src.env.components.generation.solar import SolarProduction
from app.src.env.components.generation.wind import WindProduction
from app.src.env.components.grid.state_grid import StateGrid
from app.src.env.components.load.critical_load import CriticalLoadComponent
from app.src.env.components.load.flexible_load import FlexibleLoadComponent
from app.src.env.components.storage.battery import Battery


COMPONENT_REGISTRY = {
    "solar": SolarProduction,
    "wind": WindProduction,
    "chp": CHPProduction,
    "battery": Battery,
    "critical_load": CriticalLoadComponent,
    "flexible_load": FlexibleLoadComponent,
    "price": PriceData,
    "weather": WeatherData,
    "grid": StateGrid,
}
