# Resume lines

`scripts/make_report.py` writes these from the results files. Each line is under 115 characters and names the file that proves it. Remove the file name before you paste a line into your resume.

<!-- result:resume_lines -->
1. Matched 2019 Bitcoin fraud paper's Random Forest: F1 0.81 vs 0.79 [results/summary.json]
2. Removed 108 future-leaking inputs: honest precision-recall area 0.54, not 0.79 [results/summary.json]
3. Served fraud scores by API: 22 ms median, 64 ms 95th percentile [results/latency.json]

"Area" is the area under the precision-recall curve, for Random Forest.
<!-- end:resume_lines -->
