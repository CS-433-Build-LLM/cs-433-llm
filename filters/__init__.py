"""Data filters for scripts/prepare_data.py (README section 5.1).

A filter only selects: keep(document, record) -> bool, where True keeps the document and a filter can never
change it. Put each family of filters in its own module here (for example filters/web.py or filters/code.py)
and reference it from a data config as "filter": "filters.web:<function>". One module per topic keeps
merges painless when several of us write filters at the same time.

A filter that scores documents with a model must declare data_flops = 2 x params x tokens scored for that
source in the data config. Closed API models (GPT, Claude, Gemini, ...) may not score or select data.
"""
