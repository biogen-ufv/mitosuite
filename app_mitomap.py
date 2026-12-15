import streamlit as st
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[0] / "data"

# Fixed annotation files
ANNOTATION_FILES = {
    "ClinGenApproved": DATA_DIR / "ClinGenApproved.csv",
    "ClinVar": DATA_DIR / "clinvar_mtDNA.csv",
    "ConfirmedMutations_Foswiki": DATA_DIR / "ConfirmedMutations_Foswiki.csv",
    "MutationsRNA": DATA_DIR / "MutationsRNA_normalized_v3.csv",
    "MutationsSomatic": DATA_DIR / "MutationsSomatic_normalized.csv",
}

def load_annotation_file(path):
    try:
        df = pd.read_csv(path, dtype=str, on_bad_lines="skip")
        return df
    except Exception as e:
        st.error(f"Failed to load annotation file {path.name}: {e}")
        return None

def main():
    st.title("Compare Variants with Multiple Mutation Databases")

    uploaded_variants = st.file_uploader("Upload variants CSV file (with 'mutation' column)", type="csv")

    if not uploaded_variants:
        st.info("Please upload the variants CSV file to begin.")
        return

    try:
        variants_df = pd.read_csv(uploaded_variants)
    except Exception as e:
        st.error(f"Error reading uploaded variants CSV: {e}")
        return

    if 'mutation' not in variants_df.columns:
        st.error("Uploaded variants CSV must contain a 'mutation' column")
        return

    annotation_dfs = {}
    for name, path in ANNOTATION_FILES.items():
        df = load_annotation_file(path)
        if df is not None:
            annotation_dfs[name] = df

    if not annotation_dfs:
        st.error("No annotation files could be loaded.")
        return

    # For each annotation, filter and join the variants that match on "mutation"
    st.header("Annotation results")

    for name, anno_df in annotation_dfs.items():
        st.subheader(f"Annotations from {name}")

        # Check that 'mutation' is present in the annotation file (adapt if needed)
        if 'mutation' not in anno_df.columns:
            st.warning(f"File {name} does not have 'mutation' column; skipping.")
            continue

        merged = variants_df.merge(anno_df, how='left', on='mutation', indicator=True)
        n_found = int((merged.pop('_merge') == 'both').sum())     # rows annotated by this database

        st.write(f"Found {n_found} of {len(variants_df)} variant(s) in {name}")
        st.dataframe(merged.head(200))

        csv_bytes = merged.to_csv(index=False).encode('utf-8')
        st.download_button(f"Download annotated CSV from {name}", data=csv_bytes, file_name=f"annotated_{name}.csv", mime="text/csv", on_click="ignore")

if __name__ == "__main__":
    main()
