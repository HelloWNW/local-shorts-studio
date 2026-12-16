"""Automatic quality check of a finished job, the last stage of the pipeline (docs/qa.md).

`lss.qa.stage.run_qa` checks the job folder and decides whether a text stage should run again; `lss.qa.report` reads
what it wrote. This package's modules stay light: the script and subtitle stages import `lss.qa.feedback`.
"""
