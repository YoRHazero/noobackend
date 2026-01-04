import logging
from rich.logging import RichHandler
import site

LEVEL = logging.DEBUG
def setup_logging():
    fmt = "%(name)s - %(message)s"
    app_logger = logging.getLogger("noobackend")
    app_logger.setLevel(LEVEL)
    app_logger.propagate = False
    suppress_paths = []
    try:
        suppress_paths.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            suppress_paths.append(user_site)
    except Exception:
        pass
    rich_handler = RichHandler(
        rich_tracebacks=True,
        tracebacks_show_locals=True,
        tracebacks_suppress=suppress_paths,
        locals_max_length=10,
        locals_max_string=200,
        show_time=False,
        show_path=False,
    )
    rich_handler.setFormatter(logging.Formatter(fmt))
    for h in list(app_logger.handlers):
        app_logger.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass
    app_logger.addHandler(rich_handler)
    app_logger.info(f"Logging is set up with level {logging.getLevelName(LEVEL)}")
    