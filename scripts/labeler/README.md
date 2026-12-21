# Ink to TikZ labeler

Local tool for creating (stroke_group, tex_block) pairs from the 13 course files, so the seq2seq Transformer has hundreds of training examples instead
of separate TikZ blocks.

## Region proposals

Run the Flask app in the Conda environment that has `doclayout-yolo` installed. Auto-label always runs the hybrid pipeline, which uses three passes per page: Kraken's default BLLA line segmenter for text lines, DocLayout-YOLO on the full page for structural context (formula/table/image/graph/annotation), and DocLayout-YOLO on overlapping 1024-pixel tiles for small mark recall. Raw detections and diagnostics from all three passes are retained and written to the label JSON. The raw detector boxes, class names, confidence values, and proposal counts are available through **More tools; Show raw detector boxes** and the saved label JSON (`detector_detections` and `proposal_diagnostics`).

Each auto-label run writes a compact `_summary.json` beside the label JSON. Start the app with `python app.py --summary-only` to skip the full label and proposal JSON writes and write only the summary JSON.

The app looks for another Conda environment named `kraken_env`. Set `KRAKEN_ENV` to use another Conda environment, or set `KRAKEN_PYTHON` to its Python executable. Kraken 7's default BLLA model is used unless `KRAKEN_MODEL` points to a different model file. Kraken remains an isolated worker so its dependencies do not need to be installed in the Flask environment.

Select one region and click **Split selected region**, then draw a rectangle around the strokes to split off. Select multiple regions and click **Merge selected regions** to combine them. Each region has a kind selector and an Ignore control; ignored regions are retained in the saved labels but excluded from GPT matching. Use Save Labels after curating.