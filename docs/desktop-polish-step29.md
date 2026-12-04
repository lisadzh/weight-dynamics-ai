# Weight Dynamics: step 29

Apply at the repository root after step 28. No dependency installation or database migration is required.

## Delivered

- Navigation icons use a fixed 24px grid column rather than centering each icon-label pair.
- The complete entry illustration is presented as a framed print aligned to its text column.
- Diary cards emphasize provided values with metric icons, units in labels and separate tinted blocks. Missing metrics are disclosed separately; null is never rendered as zero. Date filters are collapsible.
- Default forecast content is limited to 1000px, explanatory text to roughly 70 characters per line. Sensitivity analysis is collapsed on request and uses compact two-column metric blocks.
- Profile text explains actual name/time-zone use and explicitly marks birth date, sex and height as optional non-inputs to W/WA. Misleading diary/profile success messages about recalculating a forecast were removed.
- Permanent sidebar access opens a reusable five-card support library. These are general reference cards, not a history of personalized offers. They are available during automatic cooldown without sending a support-view event, altering consent or resetting cooldown. Existing automatic offers, confirmed-visibility rules and restore-hidden controls remain.
- An eight-second dismissible botanical sticker follows confirmed creation/update of a measurement or diary entry. Persistent success messages remain available. No sticker judges weight change or infers a weight goal; deletes do not trigger praise.
- UI long dashes were replaced with ordinary hyphens, including backend-provided support prose at rendering time. Numeric minus semantics and source links are preserved. Trailing whitespace is removed.

## Verification and manual checks

Run the production build, ESLint, existing overview/support/activity contract checks and `git diff --check`.

Browser layout and interaction QA is not available in this environment. On the user's desktop check:

1. Sidebar icon alignment and the full illustration at normal browser zoom.
2. Diary with one supplied field, all supplied fields, null values and actual zero values. Confirm edit/delete and date filters continue working.
3. W forecast both without a result and after a real calculation; sensitivity and reading details can repeatedly expand/collapse.
4. Support library open/close/reopen using pointer and keyboard, Escape and focus return. Opening the reference library must not send `POST /api/v1/support/views`.
5. With automatic tips enabled, verify their existing visibility confirmation and cooldown still work independently.
6. Create/update a weight or diary record: sticker appears only after server confirmation, can be dismissed and returns on another successful action. Failure/cancel/delete must not produce praise.

## Next functional stage

Administrator access needs a coordinated backend/frontend change, not a decorative navigation item:

- Database role migration and guarded bootstrap command for the first administrator.
- Server-side administrator authorization on each admin endpoint; regular users cannot grant themselves a role through registration or profile editing.
- Paginated account listing, account creation, editing and deactivation. Define permanent deletion and dependent-record handling explicitly before implementing it.
- Explicit account selection to view that user's measurements and diary. Test ownership boundaries, invalid sessions, role changes and deactivated accounts.
- Administration UI and a compact validation checklist for the thesis demonstration.

After admin: persist user-selected goals and define support wording; create a clearly synthetic demo persona and reproducible history whose forecast is computed by the actual API. Goals must not be claimed as model inputs unless a separately evaluated model genuinely uses them.

Mobile design remains outside this work.
