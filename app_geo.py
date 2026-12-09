import streamlit as st
import pandas as pd
from pathlib import Path

GEO_DATA_PATH = Path(__file__).resolve().parents[0] / "data" / "haplogroup_geo_phylotree.csv"

def main():
    st.title("Geographic Origin Estimation of Mitogenome Variants")

    uploaded_variants = st.file_uploader("Upload variants CSV file (with 'mutation' column)", type="csv")

    if uploaded_variants:
        try:
            variants_df = pd.read_csv(uploaded_variants)
        except Exception as e:
            st.error(f"Error reading uploaded CSV: {e}")
            return

        if 'mutation' not in variants_df.columns:
            st.error("Uploaded variants CSV must contain a 'mutation' column")
            return

        try:
            geo_df = pd.read_csv(GEO_DATA_PATH)
        except Exception as e:
            st.error(f"Error reading geographic data file: {e}")
            return

        required_cols = {'mutation', 'region', 'frequency', 'haplogroup'}
        if not required_cols.issubset(set(geo_df.columns)):
            st.error(f"Geographic data file must contain columns: {required_cols}")
            return

        geo_filtered = geo_df[geo_df['mutation'].isin(variants_df['mutation'].unique())]

        geo_filtered = geo_filtered.dropna(subset=['frequency'])
        geo_filtered['frequency'] = pd.to_numeric(geo_filtered['frequency'], errors='coerce')
        geo_filtered = geo_filtered.dropna(subset=['frequency'])

        # Sum and sort by frequency per haplogroup to estimate probable haplogroup
        haplo_freq = geo_filtered.groupby('haplogroup')['frequency'].sum().reset_index()
        haplo_freq = haplo_freq.sort_values(by='frequency', ascending=False)

        if not haplo_freq.empty:
            probable_haplogroup = haplo_freq.iloc[0]['haplogroup']
            st.subheader(f"Most probable haplogroup: {probable_haplogroup}")
            st.dataframe(haplo_freq)
        else:
            st.warning("No haplogroup could be inferred.")

        # Aggregate frequencies by region
        region_freq = geo_filtered.groupby('region')['frequency'].sum().reset_index()
        total_freq = region_freq['frequency'].sum()
        if total_freq > 0:
            region_freq['percent'] = 100 * region_freq['frequency'] / total_freq
        else:
            st.warning("Total frequency sums to zero, cannot compute percentages")
            region_freq['percent'] = 0

        region_freq = region_freq.sort_values(by='percent', ascending=False)

        st.subheader("Estimated Geographic Origin (by frequency)")
        st.dataframe(region_freq)

        st.subheader("Geographic Frequency Percentages")
        region_freq_chart = region_freq.set_index('region')['percent']
        st.bar_chart(region_freq_chart)

        csv_bytes = region_freq.to_csv(index=False).encode('utf-8')
        st.download_button("Download geographic distribution CSV", data=csv_bytes, file_name="geographic_origin.csv", mime="text/csv", on_click="ignore")

if __name__ == "__main__":
    main()
