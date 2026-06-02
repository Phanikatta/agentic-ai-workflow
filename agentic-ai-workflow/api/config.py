"""Agentic AI – App Config"""
import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    OPENAI_API_KEY: str  = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL:   str  = os.getenv("OPENAI_MODEL", "gpt-4")
    class Config:
        env_file = ".env"
        extra    = "ignore"

settings = Settings()
