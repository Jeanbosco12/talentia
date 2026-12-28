"""Schémas d'entrée de l'API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CVText(BaseModel):
    text: str = Field(..., min_length=30, max_length=50_000, description="Texte brut du CV (anonymisé de préférence)")
    target_metier: str | None = None
    region: str | None = None
    top_k: int = Field(10, ge=1, le=50)
    experience_years: float | None = Field(None, ge=0, le=50, description="Remplace la durée lue dans le CV")


class SalaryRequest(BaseModel):
    metier: str
    region: str | None = "Île-de-France"
    experience_years: float = Field(0, ge=0, le=50)
    contract_type: str | None = "CDI"
    qualification: str | None = None
    education_level: str | None = None
    skills: list[str] = Field(default_factory=list, description="Identifiants de compétences (voir /skills)")


class Question(BaseModel):
    question: str = Field(..., min_length=5, max_length=1000)


class CompareProfiles(BaseModel):
    metier: str
    profiles: dict[str, str] = Field(..., description="libellé du profil -> texte du CV", min_length=1, max_length=20)
