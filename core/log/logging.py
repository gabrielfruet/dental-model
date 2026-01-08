import logging

from rich.logging import RichHandler


def setup_logging(
    level: int = logging.INFO, ignore_modules: list[str] | None = None
) -> None:
    ignore_modules = ignore_modules or []
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[RichHandler()],
    )

    for module in ignore_modules or []:
        logging.getLogger(module).setLevel(logging.WARNING)
