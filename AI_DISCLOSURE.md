# Project contributions and AI assistance

The student formulated the tennis coaching research question, selected the project's direction, worked with the practice recordings, and ran the professional archive preprocessing on the local Windows machine. Fine-Tennis10's authors and data providers supplied the professional skeleton and stroke records. Jeff Sackmann compiled the playing-hand data.

OpenAI ChatGPT / Codex assisted with code generation, data preparation, verification and interpretation.. The original practice segment/contact estimates came from AI-assisted visual review. They are provisional. The terminal winner and unforced-error labels come from the professional data filenames.

The optional video code adapts the existing project pose-extraction scripts. The release consolidates their common full-frame and fixed-crop paths into one entry point and preserves source-image coordinates. The original Full and ROI runs recorded script hashes `4ccde319c55e005b21bd2d9cfe26cf7eb4b67cde611421ca7cbf387fbae1b669` and `9938c9a373221b17a1520ceb1b7961f54fc9db6d8501be9879d2f0c5db3a8a2d`, respectively. Earlier project helpers are identified here as reused project code. No claim of sole student authorship is made for those helpers.

MediaPipe and OpenCV perform pose inference and decoding. NumPy, pandas, SciPy and scikit-learn supply numerical operations and logistic regression. The model inputs, labels and evaluation results are derived from the recorded data. The six practice strokes have no verified point-outcome labels. Results refer to the executed endpoint-classification and reference-range experiments.
