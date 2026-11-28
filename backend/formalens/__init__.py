"""FormaLens — multimodal document intelligence infrastructure."""

__version__ = "0.1.0.dev0"

__all__ = ["AsyncFormaLens", "FormaLens", "FormaLensAPIError", "__version__"]


def __getattr__(name: str):  # lazy, so importing formalens does not pull in httpx/FastAPI schemas
    if name in ("FormaLens", "AsyncFormaLens", "FormaLensAPIError"):
        from formalens import client

        return getattr(client, name)
    raise AttributeError(name)
