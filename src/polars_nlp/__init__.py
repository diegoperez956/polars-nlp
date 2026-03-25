"""polars-nlp: schema-aware conversational analytics for local DataFrames and CSVs."""

__version__ = "0.1.0"

from polars_nlp.data.context import DatasetContext
from polars_nlp.service.chat import DataChatSession

__all__ = ["DataChatSession", "DatasetContext", "__version__"]
