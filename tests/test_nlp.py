from talentia.nlp.skills import SkillExtractor, default_extractor
from talentia.nlp.text import normalize_text, normalize_title, split_sentences


def test_normalize_text_handles_accents_and_symbols():
    assert normalize_text("Développeur C++ / C# & .NET") == "developpeur cplusplus csharp dotnet"
    assert normalize_text(None) == ""


def test_normalize_title_removes_gender_and_contract():
    assert normalize_title("Data Analyst (H/F) - CDI") == "data analyst"
    assert normalize_title("INFIRMIER F/H") == "infirmier"


def test_split_sentences():
    assert len(split_sentences("Vous maîtrisez SQL. Anglais courant ! Télétravail possible")) == 3


def test_extract_aliases():
    ex = default_extractor()
    skills = ex.extract("Vous maîtrisez scikit learn, Power-BI et Postgres. K8s apprécié.")
    assert {"scikit_learn", "power_bi", "postgresql", "kubernetes"} <= set(skills)


def test_exact_labels_variant_misses_aliases():
    assert "postgresql" not in SkillExtractor(use_aliases=False).extract("Base Postgres")


def test_negation_is_ignored():
    ex = default_extractor()
    skills = ex.extract("La connaissance de Java n'est pas requise. Pas besoin de maîtriser Kubernetes. Python indispensable.")
    assert skills == ["python"]
    assert "java" in SkillExtractor(handle_negation=False).extract("La connaissance de Java n'est pas requise.")


def test_blocked_contexts_are_not_skills():
    ex = default_extractor()
    assert ex.extract("Processus de recrutement en deux entretiens. Suivi via un tableau de bord.") == []
    assert ex.extract("Vous piloterez le recrutement des équipes.") == ["recrutement"]


def test_word_boundaries():
    # « Java » ne doit pas être trouvé dans « JavaScript », ni « R » seul (ambigu)
    skills = default_extractor().extract("Développeur JavaScript. Niveau R1 du référentiel.")
    assert "javascript" in skills and "java" not in skills and "r_lang" not in skills
