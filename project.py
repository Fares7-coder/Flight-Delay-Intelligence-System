# project.py — backwards-compatibility shim for older versions.
# The current entry point is app.py (the standard Streamlit Cloud name).
# The old command still works:  streamlit run project.py
import app  # noqa: F401  (importing it runs app.py)
