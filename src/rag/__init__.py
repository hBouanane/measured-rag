"""A production-shaped RAG system built on hexagonal architecture.

Layers, from the inside out:
- ``domain``      — pure models and errors; imports nothing but the stdlib.
- ``ports``       — abstract interfaces the application depends on.
- ``application`` — use cases (ingest, route, retrieve, answer) built only on ports.
- ``adapters``    — vendor implementations of the ports (OpenRouter, Qdrant, ...).
- ``api``         — FastAPI edge translating HTTP to application calls.

Dependencies point inward only: adapters and api import the core; the core
never imports them.
"""
