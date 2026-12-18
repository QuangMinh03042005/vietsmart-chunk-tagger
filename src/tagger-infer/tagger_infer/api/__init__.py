"""Tầng HTTP microservice FastAPI của tagger-infer."""

from tagger_infer.api.app import create_app, run

__all__ = ["create_app", "run"]
