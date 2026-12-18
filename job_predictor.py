"""Job prediction model, data preprocessing, and resume parser for jobss.csv."""

from __future__ import annotations

import io
import re
from typing import Any

import numpy as np
import pandas as pd
from docx import Document
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

_EXPERIENCE_RANGE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[-to]+\s*(\d+(?:\.\d+)?)")
_SINGLE_NUMBER_RE = re.compile(r"(\d+(?:\.\d+)?)")
_RESUME_EXP_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)?",
    re.IGNORECASE,
)


def _clean_text(value: Any) -> str:
    """Normalize raw cell text and strip 'vide' placeholders."""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() == "vide":
        return ""
    return re.sub(r"\s+", " ", text)


def _parse_experience(exp_str: str) -> tuple[float, float]:
    """Parse 'min - max yrs' strings into numeric (min_exp, max_exp)."""
    cleaned = _clean_text(exp_str).lower()
    if not cleaned or "not mentioned" in cleaned:
        return 0.0, 0.0
    match = _EXPERIENCE_RANGE_RE.search(cleaned)
    if match:
        low, high = float(match.group(1)), float(match.group(2))
        return min(low, high), max(low, high)
    single = _SINGLE_NUMBER_RE.search(cleaned)
    if single:
        val = float(single.group(1))
        return val, val
    return 0.0, 0.0


def _split_skills(skills_str: str) -> list[str]:
    """Split pipe-separated skills into a clean list preserving display casing."""
    cleaned = _clean_text(skills_str)
    if not cleaned:
        return []
    seen: set[str] = set()
    result: list[str] = []
    for item in cleaned.split("|"):
        skill = item.strip()
        low = skill.lower()
        if skill and low != "vide" and low not in seen:
            seen.add(low)
            result.append(skill)
    return result


def _split_locations(loc_str: str) -> list[str]:
    """Split comma-separated locations into normalized city names."""
    cleaned = _clean_text(loc_str)
    if not cleaned:
        return []
    seen: set[str] = set()
    result: list[str] = []
    for item in cleaned.split(","):
        loc = re.sub(r"\.\.\.more$", "", item.strip(), flags=re.IGNORECASE).strip()
        low = loc.lower()
        if loc and low not in seen:
            seen.add(low)
            result.append(loc)
    return result


def load_and_clean_jobs(csv_path: str = "jobss.csv") -> pd.DataFrame:
    """Load jobss.csv, drop unnamed columns, normalize fields, and parse features."""
    df = pd.read_csv(csv_path, encoding="utf-8", on_bad_lines="skip")
    unnamed_cols = [c for c in df.columns if not str(c).strip() or str(c).startswith("Unnamed")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    text_cols = [
        "Job Title",
        "Job Experience Required",
        "Key Skills",
        "Role Category",
        "Location",
        "Functional Area",
        "Industry",
        "Role",
    ]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].apply(_clean_text)
        else:
            df[col] = ""

    # Keep rows that have a valid Job Title and at least one descriptive field.
    df = df[df["Job Title"] != ""].copy()
    df = df[
        (df["Key Skills"] != "") | (df["Role"] != "") | (df["Role Category"] != "")
    ].reset_index(drop=True)

    exp_parsed = df["Job Experience Required"].apply(_parse_experience)
    df["min_exp"] = exp_parsed.apply(lambda pair: pair[0])
    df["max_exp"] = exp_parsed.apply(lambda pair: pair[1])

    df["skills_list"] = df["Key Skills"].apply(_split_skills)
    df["skills_lower"] = df["skills_list"].apply(lambda items: {s.lower() for s in items})
    df["locations_list"] = df["Location"].apply(_split_locations)
    df["locations_lower"] = df["locations_list"].apply(lambda items: {loc.lower() for loc in items})

    for num_col in ("Longitude", "Latitude", "sal"):
        df[num_col] = pd.to_numeric(df.get(num_col), errors="coerce")

    df["combined_text"] = (
        df["Job Title"]
        + " "
        + df["Key Skills"].str.replace("|", " ", regex=False)
        + " "
        + df["Role"]
        + " "
        + df["Role Category"]
        + " "
        + df["Functional Area"]
        + " "
        + df["Industry"]
    ).str.strip()

    return df


def extract_resume_text(file_name: str, file_bytes: bytes) -> str:
    """Extract plain text from an uploaded PDF, DOCX, or TXT resume."""
    lower_name = file_name.lower()
    if lower_name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    if lower_name.endswith(".docx"):
        doc = Document(io.BytesIO(file_bytes))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs).strip()
    try:
        return file_bytes.decode("utf-8").strip()
    except UnicodeDecodeError:
        return file_bytes.decode("latin-1", errors="replace").strip()


def extract_experience_from_text(text: str) -> float:
    """Estimate years of experience mentioned in resume text (defaults to 0.0)."""
    if not text:
        return 0.0
    matches = [float(m.group(1)) for m in _RESUME_EXP_RE.finditer(text)]
    valid = [val for val in matches if 0.0 <= val <= 35.0]
    return max(valid) if valid else 0.0


def _fit_classifier(
    features: Any, labels: pd.Series, min_samples: int = 3
) -> tuple[LogisticRegression | None, str]:
    """Fit a balanced LogisticRegression classifier on classes with >= min_samples."""
    non_empty = labels[labels != ""]
    counts = non_empty.value_counts()
    keep_classes = counts[counts >= min_samples].index
    if len(keep_classes) < 2:
        return None, "Not enough class diversity"

    mask = labels.isin(keep_classes)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(features[mask.to_numpy()], labels[mask])
    return clf, f"{len(keep_classes)} classes"


class JobPredictor:
    """Hybrid ML role classifier and content/skill-based job recommender."""

    def __init__(self, csv_path: str = "jobss.csv") -> None:
        self.df = load_and_clean_jobs(csv_path)
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            max_features=6000,
            sublinear_tf=True,
        )
        self.job_tfidf = self.vectorizer.fit_transform(self.df["combined_text"])

        self.category_clf, self.category_info = _fit_classifier(
            self.job_tfidf, self.df["Role Category"], min_samples=3
        )
        self.role_clf, self.role_info = _fit_classifier(
            self.job_tfidf, self.df["Role"], min_samples=3
        )

        # Build canonical skill catalog sorted by frequency, then alphabetically.
        skill_freq: dict[str, int] = {}
        canonical_case: dict[str, str] = {}
        for skills in self.df["skills_list"]:
            for skill in skills:
                low = skill.lower()
                skill_freq[low] = skill_freq.get(low, 0) + 1
                canonical_case.setdefault(low, skill)

        self.all_skills = sorted(
            canonical_case.values(),
            key=lambda s: (-skill_freq[s.lower()], s.lower()),
        )
        self._skill_patterns: list[tuple[str, re.Pattern[str]]] = [
            (
                skill,
                re.compile(rf"(?<!\w){re.escape(skill.lower())}(?!\w)"),
            )
            for skill in self.all_skills
            if len(skill) >= 2
        ]

        self.all_locations = sorted(
            {loc for locs in self.df["locations_list"] for loc in locs}
        )
        self.all_industries = sorted(
            {ind for ind in self.df["Industry"] if ind}
        )
        self.all_functional_areas = sorted(
            {fa for fa in self.df["Functional Area"] if fa}
        )

    def extract_skills_from_text(self, text: str) -> list[str]:
        """Find known jobss.csv skills present in free text or resume text."""
        if not text:
            return []
        lowered = text.lower()
        found: list[str] = []
        for skill, pattern in self._skill_patterns:
            if pattern.search(lowered):
                found.append(skill)
        return found

    @staticmethod
    def _top_predictions(
        clf: LogisticRegression | None, query_vec: Any, top_k: int = 3
    ) -> list[tuple[str, float]]:
        if clf is None:
            return []
        probs = clf.predict_proba(query_vec)[0]
        top_idx = np.argsort(probs)[::-1][:top_k]
        return [(str(clf.classes_[i]), float(probs[i] * 100.0)) for i in top_idx]

    @staticmethod
    def _experience_fit(exp_years: float, min_exp: float, max_exp: float) -> float:
        if min_exp == 0.0 and max_exp == 0.0:
            return 1.0 if exp_years <= 2.0 else 0.7
        if min_exp <= exp_years <= max_exp:
            return 1.0
        distance = (min_exp - exp_years) if exp_years < min_exp else (exp_years - max_exp)
        return max(0.0, 1.0 - 0.18 * distance)

    def predict(
        self,
        query_text: str = "",
        selected_skills: list[str] | None = None,
        experience_years: float = 0.0,
        preferred_locations: list[str] | None = None,
        preferred_industries: list[str] | None = None,
        preferred_functional_areas: list[str] | None = None,
        min_salary: float = 0.0,
        salary_multiplier: float = 1.0,
        strict_location: bool = False,
        top_n: int = 10,
    ) -> dict[str, Any]:
        """Predict top roles/categories and rank matching jobs from jobss.csv."""
        selected_skills = selected_skills or []
        preferred_locations = preferred_locations or []
        preferred_industries = preferred_industries or []
        preferred_functional_areas = preferred_functional_areas or []

        extracted_from_text = self.extract_skills_from_text(query_text)
        combined_skills_map: dict[str, str] = {}
        for skill in [*selected_skills, *extracted_from_text]:
            clean = skill.strip()
            if clean:
                combined_skills_map.setdefault(clean.lower(), clean)

        student_skills_lower = set(combined_skills_map.keys())
        detected_skills = sorted(combined_skills_map.values(), key=str.lower)

        full_query = " ".join(
            [
                query_text.strip(),
                " ".join(detected_skills),
                " ".join(preferred_industries),
                " ".join(preferred_functional_areas),
            ]
        ).strip()

        if not full_query:
            full_query = "fresher trainee entry level"

        query_vec = self.vectorizer.transform([full_query])
        predicted_categories = self._top_predictions(self.category_clf, query_vec, top_k=3)
        predicted_roles = self._top_predictions(self.role_clf, query_vec, top_k=3)

        tfidf_scores = cosine_similarity(query_vec, self.job_tfidf).flatten()

        pref_locs_lower = {loc.lower() for loc in preferred_locations}
        pref_inds_lower = {ind.lower() for ind in preferred_industries}
        pref_fas_lower = {fa.lower() for fa in preferred_functional_areas}
        has_pref_filters = bool(pref_locs_lower or pref_inds_lower or pref_fas_lower)

        scores: list[float] = []
        matched_skills_col: list[str] = []
        missing_skills_col: list[str] = []

        for idx, row in self.df.iterrows():
            job_skills_lower: set[str] = row["skills_lower"]
            if student_skills_lower and job_skills_lower:
                overlap = student_skills_lower & job_skills_lower
                skill_score = len(overlap) / len(job_skills_lower)
                matched = [s for s in row["skills_list"] if s.lower() in overlap]
                missing = [s for s in row["skills_list"] if s.lower() not in overlap]
            elif student_skills_lower:
                skill_score = 0.0
                matched = []
                missing = list(row["skills_list"])
            else:
                skill_score = 0.0
                matched = []
                missing = list(row["skills_list"])

            exp_score = self._experience_fit(
                experience_years, float(row["min_exp"]), float(row["max_exp"])
            )

            pref_hits = 0
            pref_total = 0
            if pref_locs_lower:
                pref_total += 1
                if row["locations_lower"] & pref_locs_lower:
                    pref_hits += 1
            if pref_inds_lower:
                pref_total += 1
                if row["Industry"].lower() in pref_inds_lower:
                    pref_hits += 1
            if pref_fas_lower:
                pref_total += 1
                if row["Functional Area"].lower() in pref_fas_lower:
                    pref_hits += 1

            pref_score = (pref_hits / pref_total) if pref_total else 0.0

            if has_pref_filters:
                final_score = (
                    0.45 * float(tfidf_scores[idx])
                    + 0.30 * skill_score
                    + 0.15 * exp_score
                    + 0.10 * pref_score
                )
            else:
                final_score = (
                    0.50 * float(tfidf_scores[idx])
                    + 0.35 * skill_score
                    + 0.15 * exp_score
                )

            scores.append(round(min(final_score, 1.0) * 100.0, 1))
            matched_skills_col.append(", ".join(matched) if matched else "—")
            missing_skills_col.append(", ".join(missing[:6]) if missing else "—")

        result_df = self.df.copy()
        if salary_multiplier != 1.0:
            result_df["sal"] = (result_df["sal"] * salary_multiplier).round(0)
        result_df["Match Score (%)"] = scores
        result_df["Matched Skills"] = matched_skills_col
        result_df["Missing Skills"] = missing_skills_col

        if min_salary > 0:
            result_df = result_df[result_df["sal"].fillna(0) >= min_salary]

        if strict_location and pref_locs_lower:
            result_df = result_df[
                result_df["locations_lower"].apply(lambda locs: bool(locs & pref_locs_lower))
            ]

        result_df = result_df.sort_values(
            by=["Match Score (%)", "sal"], ascending=[False, False]
        ).head(top_n)

        return {
            "predicted_categories": predicted_categories,
            "predicted_roles": predicted_roles,
            "detected_skills": detected_skills,
            "recommendations": result_df.reset_index(drop=True),
        }
