from sqlalchemy.engine import Engine

from ragguard.storage import models as _models
from ragguard.storage.db import Base


def init_db(engine: Engine) -> None:
    _ = _models
    Base.metadata.create_all(engine)
