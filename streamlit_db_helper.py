"""
streamlit_db_helper.py - Streamlit-safe Database Manager Singleton
===================================================================

PROBLEM:
    Streamlit re-runs pages on every interaction, causing multiple 
    DatabaseManager instances to be created simultaneously, leading to
    DuckDB transaction conflicts.

SOLUTION:
    Use Streamlit's @st.cache_resource to create a singleton instance
    that persists across page reloads.

USAGE IN YOUR STREAMLIT PAGES:
    ```python
    import streamlit as st
    from streamlit_db_helper import get_db_manager
    
    # Get the singleton instance (cached)
    db = get_db_manager()
    
    # Use normally
    data = db.get_all_contracts(...)
    ```
"""

import streamlit as st
from db_manager import DatabaseManager
from loguru import logger


@st.cache_resource
def get_db_manager():
    """
    Get singleton DatabaseManager instance.
    
    Streamlit's @st.cache_resource ensures only ONE instance
    is created and shared across all pages and reruns.
    
    Returns:
        DatabaseManager: The singleton database manager instance
    """
    logger.info("🔄 Initializing singleton DatabaseManager...")
    return DatabaseManager()


# Alternative: Manual singleton pattern (if not using Streamlit)
_db_instance = None

def get_db_manager_manual():
    """
    Manual singleton pattern for non-Streamlit applications.
    
    Returns:
        DatabaseManager: The singleton database manager instance
    """
    global _db_instance
    if _db_instance is None:
        logger.info("🔄 Creating new DatabaseManager instance...")
        _db_instance = DatabaseManager()
    return _db_instance


# ═══════════════════════════════════════════════════════════════════════════
# MIGRATION GUIDE FOR EXISTING STREAMLIT PAGES
# ═══════════════════════════════════════════════════════════════════════════

"""
BEFORE (causes conflicts):
    from db_manager import DatabaseManager
    
    db = DatabaseManager()  # ❌ Creates new instance on every rerun
    data = db.get_all_contracts(...)


AFTER (conflict-free):
    from streamlit_db_helper import get_db_manager
    
    db = get_db_manager()  # ✅ Returns cached singleton instance
    data = db.get_all_contracts(...)


WHAT TO UPDATE IN YOUR CODE:
    1. Replace `from db_manager import DatabaseManager` 
       with `from streamlit_db_helper import get_db_manager`
    
    2. Replace `db = DatabaseManager()` 
       with `db = get_db_manager()`
    
    3. That's it! No other changes needed.


EXAMPLE - training_lab.py:
    
    # OLD CODE:
    import streamlit as st
    from db_manager import DatabaseManager
    
    st.title("Training Lab")
    db = DatabaseManager()  # ❌ Conflict risk
    
    # NEW CODE:
    import streamlit as st
    from streamlit_db_helper import get_db_manager
    
    st.title("Training Lab")
    db = get_db_manager()  # ✅ Safe singleton
"""
