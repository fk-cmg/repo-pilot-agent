# tqdm source snapshot provenance

- Investigation snapshot: `tqdm-4.68.3.tar.gz`
  - Source: `https://files.pythonhosted.org/packages/87/d7/0535a28b1f5f24f6612fb3ff1e89fb1a8d160fee0f976e0aa6803862134b/tqdm-4.68.3.tar.gz`
  - SHA-256: `00DFA48452B6B6CFAE3DD9885636C23D3422D1EC97C66D96818CBD5E0821D482`
- Human-only fix snapshot: `tqdm-4.68.4.tar.gz`
  - Source: `https://files.pythonhosted.org/packages/ae/5f/57ff8b434839e70dab45601284ea413e947a63799891b7553e5960a793a8/tqdm-4.68.4.tar.gz`
  - SHA-256: `19829C9673638F2A0B8617DA4CDCB927E831CD88BCFCB6E78D42A4D1AF131520`

The positive labels were frozen from issues 1654 and 1658 and audited against the
4.68.3-to-4.68.4 `tqdm/std.py` diff before any model evaluation. RepoPilot must receive
only `external/tqdm-4.68.3` as its repository root. The fix snapshot is for human label
auditing only.

## Label audit revision 2

The first `tqdm-format-meter-no-bar-ignores-ncols` model report described the correct
condition semantically and cited `return nobar` plus the skipped `disp_trim`, but the
version 1 label required the exact text `if not full_bar.format_called`. Version 2 keeps
that original evidence set and adds the independently verifiable equivalent chain
`FormatReplace` -> `return nobar` -> `disp_trim`. This is recorded as a post-run label
correction; the report itself was not regenerated.
