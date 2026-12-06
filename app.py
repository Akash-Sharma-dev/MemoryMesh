import uuid

import streamlit as st
from dotenv import load_dotenv

from memorymesh.database import (
    initialize_database,
    save_extraction,
    get_all_memories,
    get_all_sources,
    execute_decisions
)

from memorymesh.extractor import extract_facts
from memorymesh.schemas import ExtractedFact
from memorymesh.decision_engine import analyse_fact


load_dotenv()
initialize_database()

st.set_page_config(
    page_title="MemoryMesh",
    page_icon="🧠",
    layout="wide"
)


if "pending_extraction" not in st.session_state:
    st.session_state.pending_extraction = None

if "decision_results" not in st.session_state:
    st.session_state.decision_results = None


st.title("🧠 MemoryMesh")
st.subheader("Conflict-Aware Long-Term AI Memory")

st.write(
    "Extract → Match → Analyse → Decide → Manage Memory"
)

st.divider()

# ----------------------------------
# INPUT
# ----------------------------------

st.header("Add New Information")

statement = st.text_area(
    "Enter information to remember",
    placeholder="Example: Production server migrated to Python 3.12.",
    height=120
)

source_label = st.text_input(
    "Source (optional)",
    placeholder="Example: Project documentation"
)


# ----------------------------------
# EXTRACTION
# ----------------------------------

if st.button("Extract Facts", type="primary"):

    if not statement.strip():
        st.warning("Please enter some information.")

    else:
        try:
            with st.spinner("Extracting facts using Gemini..."):

                result = extract_facts(statement.strip())

            if not result.facts:

                st.warning("No facts could be extracted.")
                st.session_state.pending_extraction = None
                st.session_state.decision_results = None

            else:

                st.session_state.pending_extraction = {
                    "facts": [
                        fact.model_dump()
                        for fact in result.facts
                    ],
                    "statement": statement.strip(),
                    "source_label": source_label.strip(),
                    "submission_id": str(uuid.uuid4())
                }

                st.session_state.decision_results = None

                st.success("Facts extracted successfully.")

        except Exception as error:
            st.error(f"Extraction failed: {error}")


# ----------------------------------
# REVIEW EXTRACTED FACTS
# ----------------------------------

pending = st.session_state.pending_extraction

if pending:

    st.divider()
    st.header("Review Extracted Facts")

    for index, fact in enumerate(pending["facts"], start=1):
        st.write(f"**Fact {index}**")
        st.json(fact)

    st.write("**Original statement:**")
    st.info(pending["statement"])

    st.write(
        "**Source label:**",
        pending["source_label"] or "Not provided"
    )

    # ----------------------------------
    # DECISION ANALYSIS
    # ----------------------------------

    if st.button(
        "Analyse Memory Decisions",
        type="primary"
    ):

        try:
            memories = get_all_memories()
            results = []

            with st.spinner("Comparing with existing memories..."):

                for item in pending["facts"]:

                    fact = ExtractedFact.model_validate(item)

                    decision = analyse_fact(
                        fact=fact,
                        memories=memories
                    )

                    results.append({
                        "fact": item,
                        "decision": decision
                    })

            st.session_state.decision_results = results

        except Exception as error:
            st.error(f"Decision analysis failed: {error}")


# ----------------------------------
# DECISION PREVIEW
# ----------------------------------

results = st.session_state.decision_results

if results:
    
    st.divider()
    st.header("Decision Analysis Results")

    for index, result in enumerate(results, start=1):

        fact = result["fact"]
        decision = result["decision"]

        st.subheader(f"Fact {index}")

        st.write(
            f"**{fact['subject']} — "
            f"{fact['predicate']} — "
            f"{fact['object']}**"
        )

        action = decision["action"]

        st.write("**Proposed action:**", action)
        st.write("**Target memory ID:**",
                 decision.get("target_memory_id") or "None")
        st.write("**Relationship:**",
                 decision.get("relationship") or "None")
        st.write("**Reason:**", decision["reason"])

        if action == "REPLACE":
            st.warning("Proposed replacement — not applied yet.")

        elif action == "MODIFY":
            st.info("Proposed modification — not applied yet.")

        elif action == "COEXIST":
            st.info("Both facts are proposed to coexist.")

        elif action == "REJECT":
            st.error("Proposed rejection — not applied.")

        elif action == "DUPLICATE":
            st.success("Exact duplicate detected — no new record needed.")

        elif action == "ADD_NEW":
            st.success("New memory proposed — no related memory found.")

        st.divider()


    st.subheader("Apply Decisions")

    st.warning(
        "Applying decisions will modify persistent memory records. "
        "Review every proposed action before continuing."
    )

    if st.button(
        "Confirm and Apply All Decisions",
        type="primary"
    ):

        try:
            pending = st.session_state.pending_extraction

            facts = pending["facts"]
            decisions = [
                item["decision"] for item in results
            ]

            execution = execute_decisions(
                facts=facts,
                decisions=decisions,
                original_statement=pending["statement"],
                source_label=pending["source_label"],
                submission_id=pending["submission_id"]
            )

            if execution["duplicate_submission"]:

                st.info(
                    "This submission was already processed. "
                    "No changes were made."
                )

            else:

                st.success("Decisions applied successfully.")

                for item in execution["results"]:
                    st.write(
                        f"{item['action']} — "
                        f"Memory ID: {item['memory_id']}"
                    )

            st.session_state.pending_extraction = None
            st.session_state.decision_results = None

            st.rerun()

        except Exception as error:
            st.error(f"Decision execution failed: {error}")


# ----------------------------------
# STORED MEMORIES
# ----------------------------------

st.header("Stored Memories")

memories = get_all_memories()

if memories:

    st.dataframe(
        memories,
        use_container_width=True,
        hide_index=True
    )

    st.caption(f"Total stored memories: {len(memories)}")

else:

    st.info("No memories stored yet.")


# ----------------------------------
# SOURCE EXPLORER
# ----------------------------------

st.divider()
st.header("Source Explorer")

sources = get_all_sources()

if sources:

    for source in sources:

        with st.expander(
            f"Source #{source['source_id']} — "
            f"{source['source_label'] or 'Unspecified source'}"
        ):

            st.write("**Original statement**")
            st.write(source["original_statement"])

            st.write("**Source label**")
            st.write(source["source_label"] or "Not provided")

            st.write("**Source type**")
            st.write(source["source_type"])

            st.write("**Recorded at (UTC)**")
            st.write(source["recorded_at"])

            st.write("**Submission ID**")
            st.code(source["submission_id"])

else:

    st.info("No source records available yet.")