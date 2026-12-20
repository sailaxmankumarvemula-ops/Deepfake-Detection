"""Core library shared by the web app (``app/``) and the ML scripts (``ml/``).

Keep this module free of heavy imports: TensorFlow is only imported lazily by
``deepfake.classifier`` / ``deepfake.model`` so that the web layer, the data
preparation script and the test-suite start fast and run without it.
"""

__version__ = "2.2.0"
