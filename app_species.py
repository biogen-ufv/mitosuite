import re
import sys
from typing import Dict, List, Tuple
import pandas as pd
import streamlit as st


class GBKProcessor:
    """Class to handle parsing and fixing organism information in GenBank files."""

    @staticmethod
    def extract_species_name(record_text: str) -> str:
        """Extracts a clean species name (Genus_species) from GenBank record text,

        removing accession numbers, voucher info, isolates, and extra text.
        """
        # 1. Extract raw ORGANISM line
        org_match = re.search(
            r"^\s*ORGANISM\s+([^\n]*)", record_text, flags=re.MULTILINE
        )
        raw_org = org_match.group(1).strip() if org_match else ""

        # 2. Extract DEFINITION line as backup
        def_match = re.search(
            r"^\s*DEFINITION\s+([^\n]*)", record_text, flags=re.MULTILINE
        )
        raw_def = def_match.group(1).strip() if def_match else ""

        # 3. Extract SOURCE line as backup
        src_match = re.search(
            r"^\s*SOURCE\s+([^\n]*)", record_text, flags=re.MULTILINE
        )
        raw_src = src_match.group(1).strip() if src_match else ""

        candidates = [raw_org, raw_src, raw_def]

        # Regex for Genus species (e.g. Fundulus xenicus)
        # Genus starts with uppercase letter, species epithet with lowercase
        binomial_pattern = re.compile(
            r"\b([A-Z][a-z]{1,})\s+([a-z0-9\.\-]+)\b"
        )

        # Words to ignore as species epithets
        ignored_words = {
            "voucher",
            "isolate",
            "strain",
            "mitochondrion",
            "genome",
            "dna",
            "rrna",
            "cds",
            "gene",
            "complete",
            "partial",
            "clone",
            "subsp",
            "var",
            "unknown",      # 'Unknown sp.' (e.g. The One RingMap without an organism): not a species,
        }                   # so the ACCESSION is used

        for text in candidates:
            if not text or text in [".", "null", "NULL"]:
                continue

            matches = binomial_pattern.findall(text)
            for genus, epithet in matches:
                # Check that epithet is not a technical keyword or qualifier
                if (
                    epithet.lower() not in ignored_words
                    and genus.lower() not in ignored_words
                ):
                    return f"{genus}_{epithet}"

        # Fallback to the accession (VERSION, i.e. with its version, else ACCESSION) if no
        # species name could be parsed
        acc_match = re.search(
            r"^VERSION\s+([A-Za-z0-9_\.\-]+)", record_text, flags=re.MULTILINE
        ) or re.search(
            r"^ACCESSION\s+([A-Za-z0-9_\.\-]+)", record_text, flags=re.MULTILINE
        )
        raw_accession = acc_match.group(1).strip() if acc_match else "Unknown_species"
        return raw_accession.replace(" ", "_")

    @classmethod
    def fix_single_record(
        cls, record_text: str
    ) -> Tuple[str, Dict[str, str]]:
        """Processes a single GenBank record text and sets ORGANISM to Genus_species."""
        # 1. Extract Accession code for logging
        acc_match = re.search(
            r"^ACCESSION\s+([A-Za-z0-9_\.\-]+)", record_text, flags=re.MULTILINE
        )
        raw_accession = acc_match.group(1).strip() if acc_match else "N/A"

        # 2. Extract original ORGANISM text for logging
        org_match = re.search(
            r"^\s*ORGANISM\s+([^\n]*)", record_text, flags=re.MULTILINE
        )
        original_organism = org_match.group(1).strip() if org_match else ""

        # 3. Extract clean species name (e.g. Fundulus_xenicus)
        final_organism = cls.extract_species_name(record_text)

        status = "Updated" if original_organism != final_organism else "Unchanged"

        # 4. Replace ORGANISM line in the header
        if org_match:
            record_text = re.sub(
                r"^(\s*ORGANISM\s+)[^\n]*",
                rf"\g<1>{final_organism}",
                record_text,
                flags=re.MULTILINE,
            )
        else:
            # Append ORGANISM after SOURCE line if missing
            record_text = re.sub(
                r"^(\s*SOURCE\s+[^\n]*)",
                rf"\1\n  ORGANISM  {final_organism}",
                record_text,
                flags=re.MULTILINE,
            )

        # 5. Replace /organism="..." qualifier under FEATURES section
        record_text = re.sub(
            r'/organism="[^"]*"',
            f'/organism="{final_organism}"',
            record_text,
        )

        summary = {
            "Accession": raw_accession,
            "Original Organism": original_organism if original_organism else "(Empty)",
            "Updated Organism": final_organism,
            "Status": status,
        }

        return record_text, summary

    @classmethod
    def process_gbk_content(
        cls, content: str
    ) -> Tuple[str, List[Dict[str, str]]]:
        """Processes full raw content of single or multi-GBK files."""
        # Normalize line endings
        content = content.replace("\r\n", "\n").replace("\r", "\n")

        # Split multi-record GenBank files by standard '//' terminator
        raw_records = re.split(r"\n//\s*", content)

        processed_records = []
        summaries = []

        for record in raw_records:
            trimmed = record.strip()
            if not trimmed:
                continue

            updated_record, summary = cls.fix_single_record(trimmed)
            processed_records.append(updated_record)
            summaries.append(summary)

        # Reconstruct multi-GBK file content
        fixed_content = "\n//\n".join(processed_records) + "\n//\n"
        return fixed_content, summaries


def run_streamlit_app():
    """Streamlit User Interface Execution Function."""
    st.set_page_config(
        page_title="GenBank Organism Fixer", page_icon="🧬", layout="wide"
    )

    st.title("🧬 GenBank (GBK) Organism Fixer")
    st.markdown(
        """
        Upload a GenBank file (`.gbk`, `.gb`, `.txt`).
        This tool standardizes the **ORGANISM** field to the species name only (`Genus_species`),
        removing accession numbers, vouchers and extra text. Records without a species name
        (e.g. `Unknown sp.` from The One RingMap) get their accession instead.
        """
    )

    uploaded_file = st.file_uploader(
        "Choose a GenBank file", type=["gbk", "gb", "txt"]
    )

    if uploaded_file is not None:
        raw_text = uploaded_file.getvalue().decode("utf-8", errors="replace")

        with st.spinner("Processing GenBank file..."):
            fixed_content, summaries = GBKProcessor.process_gbk_content(
                raw_text
            )

        df = pd.DataFrame(summaries)

        st.subheader("Processing Summary")
        st.dataframe(df, use_container_width=True)

        updated_count = sum(
            1 for s in summaries if s["Status"] != "Unchanged"
        )
        st.success(
            f"{len(summaries)} record(s) processed. Updated: {updated_count}."
        )

        original_filename = uploaded_file.name
        base_name = original_filename.rsplit(".", 1)[0]
        download_filename = f"{base_name}_fixed.gbk"

        st.download_button(
            label="📥 Download Fixed GBK File",
            data=fixed_content,
            file_name=download_filename,
            mime="text/plain", on_click="ignore"
        )


def main():
    """Main function entry point."""
    if st.runtime.exists():
        run_streamlit_app()
    else:
        if len(sys.argv) > 1:
            input_file = sys.argv[1]
            output_file = (
                sys.argv[2]
                if len(sys.argv) > 2
                else input_file.rsplit(".", 1)[0] + "_fixed.gbk"
            )

            print(f"Reading file: {input_file}")
            with open(input_file, "r", encoding="utf-8") as f:
                content = f.read()

            fixed_content, summaries = GBKProcessor.process_gbk_content(
                content
            )

            with open(output_file, "w", encoding="utf-8") as f:
                f.write(fixed_content)

            print(
                f"Done! Saved to: {output_file}. {len(summaries)} record(s) processed."
            )
        else:
            print("CLI usage: python app_species.py <input.gbk> [output.gbk]")
            print("Or with Streamlit: streamlit run app_species.py")


if __name__ == "__main__":
    main()
