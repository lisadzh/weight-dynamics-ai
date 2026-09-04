from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from weight_dynamics.db.session import get_db_session

DatabaseSession = Annotated[
    Session,
    Depends(get_db_session),
]
