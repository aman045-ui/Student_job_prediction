"""Streamlit UI for Student Job Prediction using jobss.csv."""

from __future__ import annotations

import importlib
import inspect
import os

import pandas as pd
import streamlit as st

import job_predictor
from job_predictor import (
    JobPredictor,
    extract_experience_from_text,
    extract_resume_text,
)

st.set_page_config(
    page_title="Student Job Predictor",
    page_icon="🎯",
    layout="wide",
)


@st.cache_resource(show_spinner="Training job prediction model on jobss.csv...")
def get_predictor(_code_mtime: float, _data_mtime: float) -> JobPredictor:
    importlib.reload(job_predictor)
    return job_predictor.JobPredictor("jobss.csv")


def _render_predictions(results: dict, title: str) -> None:
    """Render ML role predictions, detected skills, job recommendations, and map."""
    st.subheader(title)

    detected_skills = results["detected_skills"]
    if detected_skills:
        st.markdown(
            "**Skills Used for Prediction:** "
            + " ".join(f"`{skill}`" for skill in detected_skills[:25])
        )
        if len(detected_skills) > 25:
            st.caption(f"+ {len(detected_skills) - 25} more skills detected")
    else:
        st.info("No specific skills from the dataset were matched; using full-text & preference matching.")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Predicted Role Category (ML)")
        if results["predicted_categories"]:
            for cat, prob in results["predicted_categories"]:
                st.progress(min(max(prob / 100.0, 0.0), 1.0), text=f"{cat} — {prob:.1f}%")
        else:
            st.write("Not enough data to predict role category.")

    with col2:
        st.markdown("#### Predicted Specific Role (ML)")
        if results["predicted_roles"]:
            for role, prob in results["predicted_roles"]:
                st.progress(min(max(prob / 100.0, 0.0), 1.0), text=f"{role} — {prob:.1f}%")
        else:
            st.write("Not enough data to predict specific role.")

    recs: pd.DataFrame = results["recommendations"]
    st.markdown("---")
    st.markdown(f"#### Top {len(recs)} Recommended Jobs for You")

    if recs.empty:
        st.warning("No jobs matched your strict filters. Try relaxing the minimum salary or location filter.")
        return

    display_cols = [
        "Match Score (%)",
        "Job Title",
        "Role",
        "Role Category",
        "Job Experience Required",
        "Location",
        "sal",
        "Matched Skills",
        "Missing Skills",
    ]
    rename_map = {"sal": "Salary (₹)"}
    display_df = recs[display_cols].rename(columns=rename_map).copy()
    display_df["Salary (₹)"] = display_df["Salary (₹)"].apply(
        lambda v: f"₹{int(v):,}" if pd.notna(v) else "N/A"
    )
    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True,
    )

    with st.expander("View Detailed Job Cards & Skill Gaps"):
        for _, row in recs.iterrows():
            st.markdown(
                f"**{row['Job Title']}** — `{row['Match Score (%)']}% match`  \n"
                f"Role: *{row['Role'] or row['Role Category']}* | "
                f"Experience: `{row['Job Experience Required'] or 'Not Mentioned'}` | "
                f"Location: `{row['Location'] or 'N/A'}` | "
                f"Salary: `₹{int(row['sal']):,}`" if pd.notna(row['sal']) else
                f"**{row['Job Title']}** — `{row['Match Score (%)']}% match`  \n"
                f"Role: *{row['Role'] or row['Role Category']}* | "
                f"Experience: `{row['Job Experience Required'] or 'Not Mentioned'}` | "
                f"Location: `{row['Location'] or 'N/A'}` | "
                f"Salary: `N/A`"
            )
            st.caption(
                f"Industry: {row['Industry'] or 'N/A'} | "
                f"Functional Area: {row['Functional Area'] or 'N/A'}"
            )
            st.markdown(
                f"- **Matched Skills:** {row['Matched Skills']}\n"
                f"- **Skills to Learn (Gap):** {row['Missing Skills']}"
            )
            st.divider()

    map_df = recs.dropna(subset=["Latitude", "Longitude"]).rename(
        columns={"Latitude": "lat", "Longitude": "lon"}
    )
    if not map_df.empty:
        st.markdown("#### Recommended Job Locations")
        st.map(map_df[["lat", "lon"]])


def main() -> None:
    code_mtime = os.path.getmtime(job_predictor.__file__)
    data_mtime = os.path.getmtime("jobss.csv") if os.path.exists("jobss.csv") else 0.0
    predictor = get_predictor(code_mtime, data_mtime)

    if "salary_multiplier" not in inspect.signature(predictor.predict).parameters:
        st.cache_resource.clear()
        importlib.reload(job_predictor)
        predictor = get_predictor(code_mtime, data_mtime)

    st.title("Student Job Prediction System")
    st.caption(
        "Predict best-fit job roles and matching openings from `jobss.csv` using either "
        "your **Resume** or **Selective & Typed Requirements**."
    )

    with st.sidebar:
        st.header("Model & Dataset Info")
        st.metric("Cleaned Job Listings", len(predictor.df))
        st.metric("Unique Skills Indexed", len(predictor.all_skills))
        st.metric("Locations Covered", len(predictor.all_locations))
        st.caption(
            f"Category Classifier: {predictor.category_info}  \n"
            f"Role Classifier: {predictor.role_info}"
        )
        st.markdown("---")
        st.subheader("Salary Settings")
        salary_adj_pct = st.slider(
            "Present Salary Adjustment (%)",
            min_value=-20,
            max_value=100,
            value=0,
            step=5,
            help="Adjust all job salaries relative to the current ₹15,000 – ₹150,000 baseline.",
        )
        salary_multiplier = 1.0 + (salary_adj_pct / 100.0)
        st.markdown("---")
        st.markdown(
            "**How it works:**\n"
            "1. **TF-IDF + Logistic Regression** predicts your top Role Categories & Roles.\n"
            "2. **Hybrid Scorer** ranks jobs using content similarity, skill overlap, "
            "experience fit, and location/industry preferences."
        )

    tab_resume, tab_manual, tab_explore = st.tabs(
        [
            "1. Predict via Resume Upload",
            "2. Predict via Selective & Typing Input",
            "3. Dataset Insights",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Resume Upload Prediction
    # ------------------------------------------------------------------
    with tab_resume:
        st.markdown("Upload your resume (`.pdf`, `.docx`, or `.txt`) to automatically extract skills and predict matching jobs.")
        uploaded_file = st.file_uploader(
            "Upload Student Resume",
            type=["pdf", "docx", "txt"],
            key="resume_uploader",
        )

        col_r1, col_r2, col_r3 = st.columns(3)
        with col_r1:
            r_locations = st.multiselect(
                "Preferred Location(s) (Optional)",
                options=predictor.all_locations,
                key="resume_locs",
            )
            r_strict_loc = st.checkbox("Strict Location Filter", value=False, key="resume_strict_loc")
        with col_r2:
            r_min_sal = st.number_input(
                "Minimum Salary Filter (₹)",
                min_value=0,
                max_value=300000,
                value=0,
                step=5000,
                key="resume_min_sal",
            )
        with col_r3:
            r_top_n = st.slider("Number of Recommendations", 3, 25, 10, key="resume_top_n")

        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            resume_text = extract_resume_text(uploaded_file.name, file_bytes)

            if not resume_text:
                st.error("Could not extract text from this file. Please try another PDF, DOCX, or TXT file.")
            else:
                auto_exp = extract_experience_from_text(resume_text)
                auto_skills = predictor.extract_skills_from_text(resume_text)

                st.success(
                    f"Parsed `{uploaded_file.name}` ({len(resume_text)} characters) — "
                    f"detected **{len(auto_skills)}** matching skills and **{auto_exp:.1f} yrs** experience."
                )

                exp_override = st.slider(
                    "Confirm / Adjust Your Experience (Years)",
                    min_value=0.0,
                    max_value=20.0,
                    value=float(min(auto_exp, 20.0)),
                    step=0.5,
                    key="resume_exp_override",
                )

                with st.expander("Preview Extracted Resume Text"):
                    st.text(resume_text[:3000] + ("..." if len(resume_text) > 3000 else ""))

                if st.button("Predict Jobs from Resume", type="primary", key="btn_predict_resume"):
                    results = predictor.predict(
                        query_text=resume_text,
                        selected_skills=auto_skills,
                        experience_years=exp_override,
                        preferred_locations=r_locations,
                        min_salary=float(r_min_sal),
                        salary_multiplier=salary_multiplier,
                        strict_location=r_strict_loc,
                        top_n=r_top_n,
                    )
                    _render_predictions(results, "Resume-Based Job Predictions")

    # ------------------------------------------------------------------
    # TAB 2: Selective & Typing Input Prediction
    # ------------------------------------------------------------------
    with tab_manual:
        st.markdown("Select your skills and preferences, or type additional skills, coursework, and career interests.")

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            m_selected_skills = st.multiselect(
                "Select Key Skills",
                options=predictor.all_skills,
                placeholder="Choose skills (e.g., Python, Java, SQL, Marketing)...",
                key="manual_skills",
            )
            m_typed_input = st.text_area(
                "Type Additional Skills, Projects, or Interests",
                placeholder="e.g., Python, machine learning, data analysis, pandas, web development, communication",
                height=110,
                key="manual_text",
            )
            m_experience = st.slider(
                "Your Experience (Years) — 0 for Fresher/Student",
                min_value=0.0,
                max_value=20.0,
                value=0.0,
                step=0.5,
                key="manual_exp",
            )

        with col_m2:
            m_locations = st.multiselect(
                "Preferred Location(s)",
                options=predictor.all_locations,
                key="manual_locs",
            )
            m_industries = st.multiselect(
                "Preferred Industry (Optional)",
                options=predictor.all_industries,
                key="manual_inds",
            )
            m_functional_areas = st.multiselect(
                "Preferred Functional Area (Optional)",
                options=predictor.all_functional_areas,
                key="manual_fas",
            )
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                m_min_sal = st.number_input(
                    "Minimum Salary Filter (₹)",
                    min_value=0,
                    max_value=300000,
                    value=0,
                    step=5000,
                    key="manual_min_sal",
                )
            with col_s2:
                m_top_n = st.slider("Top Recommendations", 3, 25, 10, key="manual_top_n")
            m_strict_loc = st.checkbox("Strict Location Filter", value=False, key="manual_strict_loc")

        if st.button("Predict Jobs from Inputs", type="primary", key="btn_predict_manual"):
            if not m_selected_skills and not m_typed_input.strip() and not m_industries and not m_functional_areas:
                st.warning("Please select at least one skill or type your skills/interests to get accurate predictions.")
            else:
                typed_skills = [
                    part.strip()
                    for part in m_typed_input.replace("\n", ",").split(",")
                    if part.strip()
                ]
                results = predictor.predict(
                    query_text=m_typed_input,
                    selected_skills=[*m_selected_skills, *typed_skills],
                    experience_years=m_experience,
                    preferred_locations=m_locations,
                    preferred_industries=m_industries,
                    preferred_functional_areas=m_functional_areas,
                    min_salary=float(m_min_sal),
                    salary_multiplier=salary_multiplier,
                    strict_location=m_strict_loc,
                    top_n=m_top_n,
                )
                _render_predictions(results, "Input-Based Job Predictions")

    # ------------------------------------------------------------------
    # TAB 3: Dataset Insights
    # ------------------------------------------------------------------
    with tab_explore:
        df = predictor.df.copy()
        if salary_multiplier != 1.0:
            df["sal"] = (df["sal"] * salary_multiplier).round(0)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Jobs", len(df))
        c2.metric("Average Salary", f"₹{df['sal'].mean():,.0f}" if df["sal"].notna().any() else "N/A")
        c3.metric("Fresher-Friendly (0 yrs min)", int((df["min_exp"] == 0).sum()))

        col_e1, col_e2 = st.columns(2)
        with col_e1:
            st.markdown("#### Top 12 Role Categories")
            cat_counts = df[df["Role Category"] != ""]["Role Category"].value_counts().head(12)
            st.bar_chart(cat_counts)

        with col_e2:
            st.markdown("#### Top 12 In-Demand Skills")
            skill_series = pd.Series(
                [s for skills in df["skills_list"] for s in skills]
            ).value_counts().head(12)
            st.bar_chart(skill_series)

        st.markdown("#### Sample Cleaned Data (`jobss.csv`)")
        st.dataframe(
            df[["Job Title", "Job Experience Required", "Key Skills", "Role Category", "Location", "Role", "sal"]].head(25),
            width="stretch",
            hide_index=True,
        )


if __name__ == "__main__":
    main()
