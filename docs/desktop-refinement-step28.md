# Weight Dynamics — desktop refinement, step 28

Applies to the supplied frontend archive from 12 November 2026, after step 27.
Extract the patch at the repository root. It contains only changed frontend files and this note. No package installation or backend migration is required.

## Changes

- Entry screen uses viewport height, reduced display typography, readable inputs and the complete original illustration (`object-fit: contain`). Content remains scrollable when errors, large browser text or a short window need more space; no content is clipped to force a fit.
- A scale dial replaces the W seal. The same dial is used by the favicon; the English name remains Weight Dynamics.
- Overview has a smaller shell, readable labels, compact chart and fewer explanations. Detailed chart interpretation, mean calculation and data requirements are available from question buttons.
- Help is available on hover, keyboard focus or click. Escape dismisses it; focus departure dismisses it; the pointer can enter the tooltip itself. Essential labels remain visible.
- Default forecast uses saved measurements. Device-category import and the synthetic demo are disclosed below the main forecast. Existing endpoints, source provenance and server checks remain authoritative.
- The diary explicitly states that manual observations do not change the current forecast. No diary values are silently substituted for device categories.
- The introductory science view has four short numbered blocks with emphasis; model inputs, limitations and research information remain in the other views.
- Registration fields use two columns. Switching sidebar sections returns to the top while preserving tab keyboard navigation.

## Meaning of saved data

| Data | Current purpose |
| --- | --- |
| Weight measurements | History, overview and W/WA research forecasts |
| Profile time zone | Calendar interpretation and relevant API context |
| Name and other optional profile fields | Personal profile; age, sex and height are not W/WA inputs |
| Manual diary | Personal record; not a current model input |
| Four device activity categories | Optional WA research forecast, with provenance and availability checks |

No claim is made that collecting optional fields improves the existing model. Integrating the manual diary requires a separate feature definition, missingness policy, training/evaluation and a server contract.

## Validation

Production TypeScript/Vite build; ESLint; 18 overview checks, 27 support checks and 19 activity contract checks. An additional server-render smoke check confirms the entry screen renders with the illustration and form.

Browser visual QA could not run: the managed preview relay was unavailable. These checks do not verify pixel layout, pointer interactions or the live backend.

Manual acceptance on the user's computer:

1. At normal browser zoom, inspect entry and overview in desktop windows around 1280×720, 1440×800 and 1920×1080; these are browser content dimensions. Check that the artwork is entirely visible and primary actions remain readable. Shorter windows, validation errors and large text may scroll.
2. Check question-button hover, pointer entry into the tooltip, Tab focus and Escape.
3. Check login errors, registration validation, switching sidebar sections, weight creation/edit/delete and refresh.
4. Check default W forecast with sufficient/insufficient history; optional WA selection and return to W. An unconfigured synthetic model must report its real error.
5. Check support preference and visibility behavior, plus the three science chapters.

## Remaining functional work

1. Admin: server-side role/authorization, account listing and management, data access rules and tests; then an admin interface. No admin permission is added by this frontend patch.
2. Goals and support: persist a chosen goal and define how support messages use it without implying a medical recommendation or model feature.
3. Demonstration: explicit synthetic persona and reproducible measurement history, with actual API-calculated outputs. Do not mix synthetic examples with real user observations.
4. Methods: keep UI, API and thesis descriptions consistent about model inputs, the research snapshot, comparison with Persistence and sensitivity analysis rather than SHAP.

Mobile design remains outside this phase.
