# P1 read experiments

All settings default to off. Values are case-sensitive. No change to persisted records.

| Variable | Values | Limits (upper bounds) |
| --- | --- | --- |
| STENO_351_INLINE_DATE | off, strict | STENO_351_INLINE_DATE_MAX_HITS=4, STENO_351_INLINE_DATE_MAX_TOK=64, two dates per block |
| STENO_351_UPDATE_BADGE | off, explicit, strict_lexical | STENO_351_UPDATE_BADGE_MAX=2 |
| STENO_351_CLOCK_GATE | off, render_only, full | STENO_351_CLOCK_MAX_ACTIVE=2 |

Date and update annotations are made after folding. Use l4_renderer.display_stats on the final receipt, not a regex over user text. AnnotatedSpan offsets are relative to the rendered block. p1_display.inverse_receipt is for source comparisons only; the actual delivered text is billed. No query-clock substitution. Strict lexical revisions require two delivered unambiguous statements with the same claim key; an existing authority label must itself be supported after commit.

Clockwork render_only keeps Due and native scoring, but filters visible clues; different packing costs can still change the delivered set. Full also gates proactive retrieval boosts. Neither mode removes matching original records from ordinary retrieval. Deduplication uses the current authorized snapshot, not a cross-user cache.

## Due row-parser experiment

`STENO_353_DUE_PREFILTER=1` skips candidate extraction only when a sentence has no
possible date, duration or clock marker under the current resolvers. Cancellation,
supersession and explicit-target invalidations still run first. The default is off.
This avoids some regex scans on a new index, not work on a Due snapshot hit. Extend
the necessary-marker tests and guard together with any new resolver grammar.
