"""Compatibility entry point for the complete evaluation workflow.

The older script wrote only partial metrics and omitted ROC-AUC and error
rates. Delegate to the current reproducible training/evaluation pipeline so
running this legacy command cannot overwrite the dashboard with stale fields.
"""
from train_model import main


if __name__ == "__main__":
    main()
