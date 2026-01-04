from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import FilePath, field_validator
from pathlib import Path
from functools import lru_cache
import logging
logger = logging.getLogger("noobackend.config")
class EnvironmentSettings(BaseSettings):
    clear_box_path: FilePath
    clear_products_stage: str
    grism_box_path: FilePath
    grism_products_stage: str
    
    # Database URLs
    cache_db_url: str
    catalog_db_url: str
    
    # Directories
    temp_dir: Path
    assets_dir: Path
    
    # Worker settings
    max_workers: int = 2
    temp_cleanup_interval_minutes: int = 60
    
    BASE_DIR: Path = Path(__file__).parent.parent.resolve()
    
    @property
    def TEMP_FITTING_TRACE_DIR(self) -> Path:
        return self.temp_dir / "fitting_traces"
    @property
    def ASSETS_FITTING_TRACE_DIR(self) -> Path:
        return self.assets_dir / "fitting_traces"
    @property
    def TEMP_FITTING_PLOT_DIR(self) -> Path:
        return self.temp_dir / "fitting_plots"
    @property
    def ASSETS_FITTING_PLOT_DIR(self) -> Path:
        return self.assets_dir / "fitting_plots"
    
    @property
    def APP_FOLDER_LIST(self) -> list[Path]:
        return [
            self.TEMP_FITTING_TRACE_DIR,
            self.ASSETS_FITTING_TRACE_DIR,
            self.TEMP_FITTING_PLOT_DIR,
            self.ASSETS_FITTING_PLOT_DIR,
        ]
    
    @field_validator("clear_box_path", "grism_box_path", "temp_dir", "assets_dir", mode="before")
    @classmethod
    def make_path_absolute(cls, v: str | Path) -> Path:
        path = Path(v)
        if not path.is_absolute():
            base_dir = Path(__file__).parent.parent.resolve()
            path = base_dir / path
        return path
    
    @field_validator("cache_db_url", "catalog_db_url", mode="before")
    @classmethod
    def make_db_url_absolute(cls, v: str) -> str:
        if not v.startswith("sqlite:///"):
            logger.warning(f"Database URL {v} does not start with 'sqlite:///', it's non-SQLite database, no path adjustment applied.")
            return v
        path_str = v[10:]
        path = Path(path_str)
        if not path.is_absolute():
            base_dir = Path(__file__).parent.parent.resolve()
            path = base_dir / path
        return f"sqlite:///{path}"

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )
    
@lru_cache
def get_env_settings() -> EnvironmentSettings:
    return EnvironmentSettings()